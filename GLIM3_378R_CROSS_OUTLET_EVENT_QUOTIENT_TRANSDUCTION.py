#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 378R — 교차매체 사건몫 전사의 1% 직접발동을 검사한다.

두 독립 매체의 같은 날짜 기사에서 희소 사건낱말을 변수칸으로 몫낸 뒤,
반복된 5낱말 원천틀→목표틀을 포화 정수횟수로만 학습한다. 시험에서는 새
사건낱말의 exact GLIM 주소를 복사하고 저장 목표틀을 후보 없이 직접 방출한다.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import html
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Iterable
import zipfile

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137


코드버전 = "GLIM3_378R_CROSS_OUTLET_EVENT_QUOTIENT_TRANSDUCTION_V2"
자료경로 = Path(r"D:\COPURS_말뭉치\NIKL_NEWSPAPER_2025_v1.0.zip")
원천멤버 = "NIKL_NEWSPAPER_2025_v1.0/NIRW2500000001.json"
목표멤버 = "NIKL_NEWSPAPER_2025_v1.0/NIRW2500000002.json"
카드경로 = Path("GLIM3_378R_교차매체_사건몫전사_1퍼센트_직접카드.md")
기본출력 = Path("_glim3_378r_local/glim3_378r_results.json")

매체별_바이트 = 4_000_000
최대_초 = 600.0
빈도상한 = 64
창반폭 = 2
횟수상한 = (1 << 16) - 1
부트스트랩횟수 = 2_000

HTML표지 = re.compile(r"<[^>]+>")
문장경계 = re.compile(r"[.!?。！？\n]+")
기사낱말 = re.compile(r"[가-힣]{2,}|\d+(?:[.,]\d+)*")
글몸낱말 = re.compile(r"[가-힣]{2,}")

Atom = tuple[str, int | bytes]
Template = tuple[Atom, ...]


@dataclass(frozen=True)
class 문서:
    식별자: str
    날짜: str
    본문: str
    기사낱말집합: frozenset[str]
    문장들: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class 기사쌍:
    원천: 문서
    목표: 문서
    점수: int
    공통닻: tuple[str, ...]


@dataclass(frozen=True)
class 전사행:
    날짜: str
    원천문서: str
    목표문서: str
    원천낱말: tuple[str, ...]
    목표낱말: tuple[str, ...]
    원천틀: Template
    목표틀: Template
    변수낱말: tuple[str, ...]
    변수주소: tuple[bytes, ...]
    원천문장해시: str
    목표문장해시: str
    원천창해시: str
    목표창해시: str


@dataclass(frozen=True)
class 규칙:
    원천틀: Template
    목표틀: Template
    날짜수: int
    닻묶음수: int
    관측수: int
    학습닻주소: frozenset[bytes]


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 조각 in iter(lambda: 손잡이.read(1 << 20), b""):
            해시.update(조각)
    return 해시.hexdigest()


def 원자JSON(내용: dict[str, Any], 경로: Path) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_suffix(경로.suffix + ".tmp")
    임시.write_text(
        json.dumps(내용, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(임시, 경로)


def 짧은해시(문자열: str) -> str:
    return hashlib.sha256(문자열.encode("utf-8")).hexdigest()


def 본문정리(원문단락: list[dict[str, Any]]) -> str:
    조각들: list[str] = []
    for 단락 in 원문단락:
        값 = html.unescape(str(단락.get("form", "")))
        값 = HTML표지.sub(" ", 값)
        값 = re.sub(r"\s+", " ", 값).strip()
        if 값:
            조각들.append(값)
    return "\n".join(조각들)


def 문장토큰화(본문: str) -> tuple[tuple[str, ...], ...]:
    결과: list[tuple[str, ...]] = []
    for 조각 in 문장경계.split(본문):
        낱말들 = tuple(글몸낱말.findall(조각))
        if len(낱말들) >= 5:
            결과.append(낱말들)
    return tuple(결과)


def 문서읽기(
    압축: zipfile.ZipFile, 멤버: str, 바이트상한: int
) -> tuple[list[문서], int]:
    원본 = json.load(압축.open(멤버))
    결과: list[문서] = []
    누적 = 0
    for 항목 in 원본["document"]:
        본문 = 본문정리(항목.get("paragraph", []))
        크기 = len(본문.encode("utf-8"))
        if 결과 and 누적 + 크기 > 바이트상한:
            break
        누적 += 크기
        메타 = 항목.get("metadata", {})
        결과.append(
            문서(
                식별자=str(항목["id"]),
                날짜=str(메타.get("date", "")),
                본문=본문,
                기사낱말집합=frozenset(기사낱말.findall(본문)),
                문장들=문장토큰화(본문),
            )
        )
    return 결과, 누적


def 학습날짜인가(날짜: str) -> bool:
    return hashlib.sha256(날짜.encode("ascii", "strict")).digest()[0] <= 191


def 문서빈도(문서들: Iterable[문서]) -> Counter[str]:
    빈도: Counter[str] = Counter()
    for 한문서 in 문서들:
        빈도.update(한문서.기사낱말집합)
    return 빈도


def 기사희소닻인가(낱말: str, 원천빈도: Counter[str], 목표빈도: Counter[str]) -> bool:
    형태통과 = 낱말[0].isdigit() or (len(낱말) >= 3 and 낱말.isalpha())
    return (
        형태통과
        and 1 <= 원천빈도[낱말] <= 빈도상한
        and 1 <= 목표빈도[낱말] <= 빈도상한
    )


def 변수희소닻인가(낱말: str, 원천빈도: Counter[str], 목표빈도: Counter[str]) -> bool:
    return (
        len(낱말) >= 3
        and all("가" <= 글자 <= "힣" for 글자 in 낱말)
        and 원천빈도[낱말] <= 빈도상한
        and 목표빈도[낱말] <= 빈도상한
    )


def 기사쌍만들기(
    원천문서들: list[문서],
    목표문서들: list[문서],
    원천빈도: Counter[str],
    목표빈도: Counter[str],
) -> list[기사쌍]:
    날짜별목표: dict[str, list[문서]] = defaultdict(list)
    for 한문서 in 목표문서들:
        날짜별목표[한문서.날짜].append(한문서)
    결과: list[기사쌍] = []
    for 원천 in 원천문서들:
        후보들: list[tuple[int, str, 문서, tuple[str, ...]]] = []
        for 목표 in 날짜별목표.get(원천.날짜, []):
            공통 = tuple(
                sorted(
                    낱말
                    for 낱말 in 원천.기사낱말집합 & 목표.기사낱말집합
                    if 기사희소닻인가(낱말, 원천빈도, 목표빈도)
                )
            )
            if len(공통) < 2:
                continue
            점수 = sum(
                (129 - 원천빈도[낱말]) + (129 - 목표빈도[낱말]) for 낱말 in 공통
            )
            후보들.append((점수, 목표.식별자, 목표, 공통))
        if 후보들:
            최고점 = max(후보[0] for 후보 in 후보들)
            동점 = min((후보 for 후보 in 후보들 if 후보[0] == 최고점), key=lambda x: x[1])
            결과.append(기사쌍(원천=원천, 목표=동점[2], 점수=동점[0], 공통닻=동점[3]))
    return 결과


def 주소(
    낱말: str, 주소대낱말: dict[bytes, str], 오류: dict[str, int]
) -> bytes:
    값 = g137.word_address(낱말)
    앞 = 주소대낱말.setdefault(값, 낱말)
    if 앞 != 낱말:
        오류["주소충돌"] += 1
    try:
        복원 = g137.restore_word(값)
    except Exception:
        오류["왕복오류"] += 1
    else:
        if 복원 != 낱말:
            오류["왕복오류"] += 1
    return 값


def 틀만들기(
    창: tuple[str, ...], 슬롯: dict[str, int], 주소대낱말: dict[bytes, str], 오류: dict[str, int]
) -> Template:
    원자들: list[Atom] = []
    for 낱말 in 창:
        if 낱말 in 슬롯:
            원자들.append(("S", 슬롯[낱말]))
        else:
            원자들.append(("W", 주소(낱말, 주소대낱말, 오류)))
    return tuple(원자들)


def 틀직렬화(틀: Template) -> str:
    조각들: list[str] = []
    for 종류, 값 in 틀:
        조각들.append(f"S{값}" if 종류 == "S" else f"W{bytes(값).hex()}")
    return "|".join(조각들)


def 전사행만들기(
    기사쌍들: list[기사쌍],
    원천빈도: Counter[str],
    목표빈도: Counter[str],
    주소대낱말: dict[bytes, str],
    오류: dict[str, int],
) -> list[전사행]:
    결과: list[전사행] = []
    중복: set[tuple[str, str, str, str]] = set()
    for 한쌍 in 기사쌍들:
        for 원천문장 in 한쌍.원천.문장들:
            원천희소 = {
                낱말 for 낱말 in 원천문장 if 변수희소닻인가(낱말, 원천빈도, 목표빈도)
            }
            if not 원천희소:
                continue
            for 목표문장 in 한쌍.목표.문장들:
                목표희소 = {
                    낱말 for 낱말 in 목표문장 if 변수희소닻인가(낱말, 원천빈도, 목표빈도)
                }
                공통 = sorted(원천희소 & 목표희소)
                for 중심닻 in 공통:
                    원천위치 = [i for i, 값 in enumerate(원천문장) if 값 == 중심닻]
                    목표위치 = [i for i, 값 in enumerate(목표문장) if 값 == 중심닻]
                    if len(원천위치) != 1 or len(목표위치) != 1:
                        continue
                    si, ti = 원천위치[0], 목표위치[0]
                    if si < 창반폭 or si + 창반폭 >= len(원천문장):
                        continue
                    if ti < 창반폭 or ti + 창반폭 >= len(목표문장):
                        continue
                    원천창 = tuple(원천문장[si - 창반폭 : si + 창반폭 + 1])
                    목표창 = tuple(목표문장[ti - 창반폭 : ti + 창반폭 + 1])
                    원천창희소 = {
                        낱말 for 낱말 in 원천창 if 변수희소닻인가(낱말, 원천빈도, 목표빈도)
                    }
                    목표창희소 = {
                        낱말 for 낱말 in 목표창 if 변수희소닻인가(낱말, 원천빈도, 목표빈도)
                    }
                    if not 원천창희소 or 원천창희소 != 목표창희소:
                        continue
                    if any(원천창.count(낱말) != 1 or 목표창.count(낱말) != 1 for 낱말 in 원천창희소):
                        continue
                    변수낱말 = tuple(dict.fromkeys(낱말 for 낱말 in 원천창 if 낱말 in 원천창희소))
                    슬롯 = {낱말: i for i, 낱말 in enumerate(변수낱말)}
                    원천틀 = 틀만들기(원천창, 슬롯, 주소대낱말, 오류)
                    목표틀 = 틀만들기(목표창, 슬롯, 주소대낱말, 오류)
                    키 = (
                        한쌍.원천.식별자,
                        한쌍.목표.식별자,
                        " ".join(원천창),
                        " ".join(목표창),
                    )
                    if 키 in 중복:
                        continue
                    중복.add(키)
                    변수주소 = tuple(주소(낱말, 주소대낱말, 오류) for 낱말 in 변수낱말)
                    결과.append(
                        전사행(
                            날짜=한쌍.원천.날짜,
                            원천문서=한쌍.원천.식별자,
                            목표문서=한쌍.목표.식별자,
                            원천낱말=원천창,
                            목표낱말=목표창,
                            원천틀=원천틀,
                            목표틀=목표틀,
                            변수낱말=변수낱말,
                            변수주소=변수주소,
                            원천문장해시=짧은해시(" ".join(원천문장)),
                            목표문장해시=짧은해시(" ".join(목표문장)),
                            원천창해시=짧은해시(" ".join(원천창)),
                            목표창해시=짧은해시(" ".join(목표창)),
                        )
                    )
    return 결과


def 규칙학습(학습행들: list[전사행]) -> tuple[dict[Template, 규칙], dict[tuple[int, int], Template]]:
    목표횟수: dict[Template, Counter[Template]] = defaultdict(Counter)
    날짜들: dict[Template, set[str]] = defaultdict(set)
    닻묶음들: dict[Template, set[tuple[bytes, ...]]] = defaultdict(set)
    닻주소들: dict[Template, set[bytes]] = defaultdict(set)
    길이칸목표: dict[tuple[int, int], Counter[Template]] = defaultdict(Counter)
    for 행 in 학습행들:
        현재 = 목표횟수[행.원천틀][행.목표틀]
        목표횟수[행.원천틀][행.목표틀] = min(횟수상한, 현재 + 1)
        날짜들[행.원천틀].add(행.날짜)
        닻묶음들[행.원천틀].add(행.변수주소)
        닻주소들[행.원천틀].update(행.변수주소)
        칸 = (len(행.변수주소), 5 - len(행.변수주소))
        길이칸목표[칸][행.목표틀] += 1
    규칙들: dict[Template, 규칙] = {}
    for 원천틀, 분포 in 목표횟수.items():
        if len(날짜들[원천틀]) < 2 or len(닻묶음들[원천틀]) < 2 or len(분포) != 1:
            continue
        목표틀, 관측수 = next(iter(분포.items()))
        규칙들[원천틀] = 규칙(
            원천틀=원천틀,
            목표틀=목표틀,
            날짜수=len(날짜들[원천틀]),
            닻묶음수=len(닻묶음들[원천틀]),
            관측수=관측수,
            학습닻주소=frozenset(닻주소들[원천틀]),
        )
    최빈틀: dict[tuple[int, int], Template] = {}
    for 칸, 분포 in 길이칸목표.items():
        최고 = max(분포.values())
        최빈틀[칸] = min(
            (틀 for 틀, 수 in 분포.items() if 수 == 최고), key=틀직렬화
        )
    return 규칙들, 최빈틀


def 전사소유권순환(규칙들: dict[Template, 규칙]) -> tuple[dict[Template, Template], float]:
    칸별: dict[tuple[int, int], list[Template]] = defaultdict(list)
    for 원천틀, 한규칙 in 규칙들.items():
        슬롯수 = sum(1 for 종류, _ in 한규칙.목표틀 if 종류 == "S")
        칸별[(슬롯수, 5 - 슬롯수)].append(원천틀)
    결과: dict[Template, Template] = {}
    이동 = 0
    for 원천목록 in 칸별.values():
        원천목록.sort(key=틀직렬화)
        if len(원천목록) == 1:
            원천 = 원천목록[0]
            결과[원천] = 규칙들[원천].목표틀
            continue
        목표목록 = [규칙들[원천].목표틀 for 원천 in 원천목록]
        회전 = 목표목록[1:] + 목표목록[:1]
        for 원천, 목표 in zip(원천목록, 회전):
            결과[원천] = 목표
            if 목표 != 규칙들[원천].목표틀:
                이동 += 1
    이동률 = 이동 / len(규칙들) if 규칙들 else 0.0
    return 결과, 이동률


def 틀방출(틀: Template, 변수낱말: tuple[str, ...]) -> tuple[str, ...] | None:
    출력: list[str] = []
    for 종류, 값 in 틀:
        if 종류 == "S":
            번호 = int(값)
            if 번호 >= len(변수낱말):
                return None
            출력.append(변수낱말[번호])
        else:
            출력.append(g137.restore_word(bytes(값)))
    return tuple(출력)


def 입력계약검사(
    학습쌍: list[기사쌍], 시험쌍: list[기사쌍], 학습행: list[전사행], 시험행: list[전사행],
    오류: dict[str, int], 처리바이트: int
) -> dict[str, Any]:
    학습문장해시 = {값 for 행 in 학습행 for 값 in (행.원천문장해시, 행.목표문장해시)}
    시험문장해시 = {값 for 행 in 시험행 for 값 in (행.원천문장해시, 행.목표문장해시)}
    학습창해시 = {값 for 행 in 학습행 for 값 in (행.원천창해시, 행.목표창해시)}
    시험창해시 = {값 for 행 in 시험행 for 값 in (행.원천창해시, 행.목표창해시)}
    문장중복 = len(학습문장해시 & 시험문장해시)
    창중복 = len(학습창해시 & 시험창해시)
    실제형참조 = 학습행[:16]
    실제형원천불일치 = sum(
        틀방출(행.원천틀, 행.변수낱말) != 행.원천낱말 for 행 in 실제형참조
    )
    실제형목표불일치 = sum(
        틀방출(행.목표틀, 행.변수낱말) != 행.목표낱말 for 행 in 실제형참조
    )
    통과 = (
        len(학습쌍) >= 16 and len(시험쌍) >= 8 and len(학습행) >= 128 and
        len(시험행) >= 32 and 문장중복 == 0 and 창중복 == 0 and
        오류["주소충돌"] == 0 and 오류["왕복오류"] == 0 and 처리바이트 <= 8_000_000
        and len(실제형참조) == 16 and 실제형원천불일치 == 0 and 실제형목표불일치 == 0
    )
    return {
        "pass": 통과,
        "학습_기사쌍": len(학습쌍), "시험_기사쌍": len(시험쌍),
        "학습_후보창": len(학습행), "시험_후보창": len(시험행),
        "문장_SHA_교차중복": 문장중복, "창_SHA_교차중복": 창중복,
        "주소충돌": 오류["주소충돌"], "왕복오류": 오류["왕복오류"],
        "처리_UTF8_bytes": 처리바이트,
        "실제형_정수참조수": len(실제형참조),
        "실제형_원천복원불일치": 실제형원천불일치,
        "실제형_목표복원불일치": 실제형목표불일치,
    }


def 엄격미본행(
    시험행들: list[전사행], 학습행들: list[전사행]
) -> list[전사행]:
    학습닻 = {주소 for 행 in 학습행들 for 주소 in 행.변수주소}
    학습문장 = {값 for 행 in 학습행들 for 값 in (행.원천문장해시, 행.목표문장해시)}
    학습창 = {값 for 행 in 학습행들 for 값 in (행.원천창해시, 행.목표창해시)}
    return [
        행 for 행 in 시험행들
        if all(주소 not in 학습닻 for 주소 in 행.변수주소)
        and 행.원천문장해시 not in 학습문장 and 행.목표문장해시 not in 학습문장
        and 행.원천창해시 not in 학습창 and 행.목표창해시 not in 학습창
    ]


def 직접발동검사(
    규칙들: dict[Template, 규칙], 엄격행들: list[전사행], 순환틀: dict[Template, Template],
    순환이동률: float, 주소대낱말: dict[bytes, str], 오류: dict[str, int]
) -> dict[str, Any]:
    발동 = 0
    방출오류 = 0
    for 행 in 엄격행들:
        한규칙 = 규칙들.get(행.원천틀)
        if 한규칙 is None:
            continue
        if any(주소 in 한규칙.학습닻주소 for 주소 in 행.변수주소):
            continue
        출력 = 틀방출(한규칙.목표틀, 행.변수낱말)
        if 출력 is None:
            continue
        발동 += 1
        for 낱말 in 출력:
            값 = 주소(낱말, 주소대낱말, 오류)
            if g137.restore_word(값) != 낱말:
                방출오류 += 1
    발동률 = 발동 / len(엄격행들) if 엄격행들 else 0.0
    고정점 = sum(
        순환틀.get(원천) == 한규칙.목표틀 for 원천, 한규칙 in 규칙들.items()
    )
    통과 = (
        len(규칙들) >= 16 and len(엄격행들) >= 32 and 발동률 >= 0.20
        and 고정점 == 0 and 순환이동률 >= 0.95 and 방출오류 == 0
        and 오류["주소충돌"] == 0 and 오류["왕복오류"] == 0
    )
    return {
        "pass": 통과, "고유_전사규칙": len(규칙들), "엄격미본_시험행": len(엄격행들),
        "발동행": 발동, "발동률": 발동률, "순환_고정점": 고정점,
        "순환_규칙이동률": 순환이동률, "후보조회수": 0,
        "방출주소_왕복오류": 방출오류,
    }


def 점수벡터(
    엄격행들: list[전사행], 규칙들: dict[Template, 규칙], 순환틀: dict[Template, Template],
    최빈틀: dict[tuple[int, int], Template]
) -> dict[str, list[bool] | list[float] | int]:
    팔들 = {"주력": [], "소유권순환": [], "원천복사": [], "길이칸최빈": []}
    주력낱말정확: list[float] = []
    주력발동 = 0
    for 행 in 엄격행들:
        기대 = 행.목표낱말
        한규칙 = 규칙들.get(행.원천틀)
        주력 = 틀방출(한규칙.목표틀, 행.변수낱말) if 한규칙 else None
        순환 = 틀방출(순환틀[행.원천틀], 행.변수낱말) if 행.원천틀 in 순환틀 else None
        칸 = (len(행.변수주소), 5 - len(행.변수주소))
        최빈 = 틀방출(최빈틀[칸], 행.변수낱말) if 칸 in 최빈틀 else None
        팔들["주력"].append(주력 == 기대)
        팔들["소유권순환"].append(순환 == 기대)
        팔들["원천복사"].append(행.원천낱말 == 기대)
        팔들["길이칸최빈"].append(최빈 == 기대)
        if 주력 is not None:
            주력발동 += 1
            주력낱말정확.append(sum(a == b for a, b in zip(주력, 기대)) / 5.0)
    return {**팔들, "주력낱말정확": 주력낱말정확, "주력발동": 주력발동}


def 묶음부트스트랩(
    날짜들: list[str], 주력: list[bool], 대조: list[bool]
) -> tuple[float, float]:
    날짜별인덱스: dict[str, list[int]] = defaultdict(list)
    for i, 날짜 in enumerate(날짜들):
        날짜별인덱스[날짜].append(i)
    고유날짜 = sorted(날짜별인덱스)
    if not 고유날짜:
        return 0.0, 0.0
    난수 = random.Random(0x3780001)
    차이들: list[float] = []
    for _ in range(부트스트랩횟수):
        표본인덱스: list[int] = []
        for _ in 고유날짜:
            뽑은날짜 = 고유날짜[난수.randrange(len(고유날짜))]
            표본인덱스.extend(날짜별인덱스[뽑은날짜])
        차이들.append(
            sum(주력[i] for i in 표본인덱스) / len(표본인덱스)
            - sum(대조[i] for i in 표본인덱스) / len(표본인덱스)
        )
    차이들.sort()
    return 차이들[int(0.025 * len(차이들))], 차이들[int(0.975 * len(차이들)) - 1]


def 성능채점(
    엄격행들: list[전사행], 규칙들: dict[Template, 규칙], 순환틀: dict[Template, Template],
    최빈틀: dict[tuple[int, int], Template]
) -> dict[str, Any]:
    점수 = 점수벡터(엄격행들, 규칙들, 순환틀, 최빈틀)
    분모 = len(엄격행들)
    정확률 = {
        팔: sum(점수[팔]) / 분모 for 팔 in ("주력", "소유권순환", "원천복사", "길이칸최빈")
    }
    최강단순팔 = max(("원천복사", "길이칸최빈"), key=lambda 팔: 정확률[팔])
    최강전체팔 = max(("소유권순환", "원천복사", "길이칸최빈"), key=lambda 팔: 정확률[팔])
    낱말정확목록 = list(점수["주력낱말정확"])
    낱말정확 = sum(낱말정확목록) / len(낱말정확목록) if 낱말정확목록 else 0.0
    하한, 상한 = 묶음부트스트랩(
        [행.날짜 for 행 in 엄격행들], list(점수["주력"]), list(점수[최강전체팔])
    )
    순환차이 = 정확률["주력"] - 정확률["소유권순환"]
    단순차이 = 정확률["주력"] - 정확률[최강단순팔]
    통과 = (
        정확률["주력"] >= 0.20 and 순환차이 >= 0.20 and 단순차이 >= 0.05
        and 낱말정확 >= 0.60 and 하한 > 0.0
    )
    return {
        "pass": 통과, "exact_목표창률": 정확률, "주력_minus_소유권순환": 순환차이,
        "최강_단순대조": 최강단순팔, "주력_minus_최강단순": 단순차이,
        "최강_전체대조": 최강전체팔, "발동행_낱말정확도": 낱말정확,
        "날짜묶음_bootstrap_95pct": [하한, 상한],
    }


def 실행(바이트상한: int, 최대초: float) -> dict[str, Any]:
    시작 = time.perf_counter()
    오류 = {"주소충돌": 0, "왕복오류": 0}
    주소대낱말: dict[bytes, str] = {}
    with zipfile.ZipFile(자료경로) as 압축:
        원천문서, 원천바이트 = 문서읽기(압축, 원천멤버, 바이트상한)
        목표문서, 목표바이트 = 문서읽기(압축, 목표멤버, 바이트상한)
    학습원천 = [문서 for 문서 in 원천문서 if 학습날짜인가(문서.날짜)]
    시험원천 = [문서 for 문서 in 원천문서 if not 학습날짜인가(문서.날짜)]
    학습목표 = [문서 for 문서 in 목표문서 if 학습날짜인가(문서.날짜)]
    시험목표 = [문서 for 문서 in 목표문서 if not 학습날짜인가(문서.날짜)]
    원천빈도 = 문서빈도(학습원천)
    목표빈도 = 문서빈도(학습목표)
    학습쌍 = 기사쌍만들기(학습원천, 학습목표, 원천빈도, 목표빈도)
    시험쌍 = 기사쌍만들기(시험원천, 시험목표, 원천빈도, 목표빈도)
    학습행 = 전사행만들기(학습쌍, 원천빈도, 목표빈도, 주소대낱말, 오류)
    시험행 = 전사행만들기(시험쌍, 원천빈도, 목표빈도, 주소대낱말, 오류)
    입력 = 입력계약검사(
        학습쌍, 시험쌍, 학습행, 시험행, 오류, 원천바이트 + 목표바이트
    )
    결과: dict[str, Any] = {
        "코드버전": 코드버전, "자료경로": str(자료경로), "원천멤버": 원천멤버,
        "목표멤버": 목표멤버, "카드_SHA256": 파일해시(카드경로),
        "자료_ZIP_SHA256": 파일해시(자료경로), "바이트상한_매체별": 바이트상한,
        "원천문서수": len(원천문서), "목표문서수": len(목표문서), "입력계약": 입력,
        "점수개봉": False,
    }
    if time.perf_counter() - 시작 > 최대초:
        결과.update(판정="BUDGET_LIMITED_NO_SCORE", 정지이유="입력계약 전 벽시계 상한")
        결과["벽시계초"] = time.perf_counter() - 시작
        return 결과
    if not 입력["pass"]:
        결과.update(판정="PREFLIGHT_INFORMATION_SOURCE_INSUFFICIENT_STOP")
        결과["벽시계초"] = time.perf_counter() - 시작
        return 결과
    규칙들, 최빈틀 = 규칙학습(학습행)
    순환틀, 순환이동률 = 전사소유권순환(규칙들)
    엄격행들 = 엄격미본행(시험행, 학습행)
    직접 = 직접발동검사(규칙들, 엄격행들, 순환틀, 순환이동률, 주소대낱말, 오류)
    결과["직접발동"] = 직접
    if time.perf_counter() - 시작 > 최대초:
        결과.update(판정="BUDGET_LIMITED_NO_SCORE", 정지이유="직접발동 전 벽시계 상한")
        결과["벽시계초"] = time.perf_counter() - 시작
        return 결과
    if not 직접["pass"]:
        결과.update(판정="CROSS_OUTLET_TRANSDUCTION_COVERAGE_FAIL_CLOSE_FAMILY")
        결과["벽시계초"] = time.perf_counter() - 시작
        return 결과
    성능 = 성능채점(엄격행들, 규칙들, 순환틀, 최빈틀)
    결과["점수개봉"] = True
    결과["성능"] = 성능
    결과["판정"] = (
        "CROSS_OUTLET_EVENT_QUOTIENT_TRANSDUCTION_DIRECT_PASS"
        if 성능["pass"] else "CROSS_OUTLET_TRANSDUCTION_INFORMATION_FAIL_CLOSE_FAMILY"
    )
    결과["벽시계초"] = time.perf_counter() - 시작
    if 결과["벽시계초"] > 최대초:
        결과["판정"] = "BUDGET_LIMITED_NO_SCORE"
        결과["점수개봉"] = False
        결과.pop("성능", None)
    return 결과


def 주함수() -> None:
    파서 = argparse.ArgumentParser()
    파서.add_argument("--mode", choices=("smoke", "direct"), default="direct")
    파서.add_argument("--bytes-per-outlet", type=int, default=None)
    파서.add_argument("--max-seconds", type=float, default=최대_초)
    파서.add_argument("--output", type=Path, default=기본출력)
    인수 = 파서.parse_args()
    바이트상한 = 인수.bytes_per_outlet
    if 바이트상한 is None:
        바이트상한 = 250_000 if 인수.mode == "smoke" else 매체별_바이트
    결과 = 실행(바이트상한, 인수.max_seconds)
    결과["실행모드"] = 인수.mode
    결과["실행파일_SHA256"] = 파일해시(Path(__file__))
    원자JSON(결과, 인수.output)
    print(json.dumps(결과, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    주함수()
