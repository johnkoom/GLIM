#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 379S — 본문책임 미본 해시태그의 1% 입력정보 계약을 감사한다.

성능점수나 책임연결 학습 전에, 순한글 GLIM58 화물만으로 학습 미본 해시태그
전체를 직전 본문 64어절의 2~4개 순서보존 화물로 만들 수 있는 비율을 센다.
계약률이 20% 미만이면 카드대로 학습과 성능점수를 열지 않는다.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import zipfile

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137


코드버전 = "GLIM3_379S_HASHTAG_TARGET_INFORMATION_CONTRACT_V1"
자료경로 = Path(r"D:\COPURS_말뭉치\NIKL_Online_Posting_Materials_Corpus_2025_v1.0.zip")
카드경로 = Path("GLIM3_379S_본문책임_미본해시태그_1퍼센트_직접카드.md")
기본출력 = Path("_glim3_379s_local/glim3_379s_input_contract_results.json")

처리상한 = 19_000_000
문맥폭 = 64
최소부품 = 2
최대부품 = 4
최대초 = 600.0

해시표지 = re.compile(r"#[^\s#]+")
순한글 = re.compile(r"^[가-힣]+$")
일반어절 = re.compile(r"(?<![가-힣A-Za-z0-9])[가-힣]{2,20}(?![가-힣A-Za-z0-9])")


@dataclass(frozen=True)
class 태그행:
    문서해시: str
    태그: str
    부품: tuple[str, ...] | None
    최소폭: int | None
    문맥: tuple[str, ...]


def 파일해시(경로: Path) -> str:
    h = hashlib.sha256()
    with 경로.open("rb") as f:
        for 조각 in iter(lambda: f.read(1 << 20), b""):
            h.update(조각)
    return h.hexdigest()


def 문자열해시(값: str) -> str:
    return hashlib.sha256(값.encode("utf-8")).hexdigest()


def 원자JSON(내용: dict[str, Any], 경로: Path) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_suffix(경로.suffix + ".tmp")
    임시.write_text(json.dumps(내용, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(임시, 경로)


def 문서바이트(문서: dict[str, Any]) -> int:
    return len(json.dumps(문서, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def 문서문자열(문서: dict[str, Any]) -> str:
    return "\n".join(str(p.get("form") or "") for p in 문서.get("paragraph", []))


def 분할후보(태그: str, 어휘: set[str]) -> list[tuple[str, ...]]:
    결과: list[tuple[str, ...]] = []

    def 잇기(시작: int, 부품: list[str]) -> None:
        if 시작 == len(태그):
            if 최소부품 <= len(부품) <= 최대부품:
                결과.append(tuple(부품))
            return
        if len(부품) >= 최대부품:
            return
        for 끝 in range(시작 + 2, min(len(태그), 시작 + 20) + 1):
            조각 = 태그[시작:끝]
            if 조각 in 어휘:
                잇기(끝, 부품 + [조각])

    잇기(0, [])
    return 결과


def 최소순서폭(문맥: tuple[str, ...], 부품: tuple[str, ...]) -> int | None:
    최선: int | None = None
    for 첫, 값 in enumerate(문맥):
        if 값 != 부품[0]:
            continue
        위치 = 첫
        for 목표 in 부품[1:]:
            위치 += 1
            while 위치 < len(문맥) and 문맥[위치] != 목표:
                위치 += 1
            if 위치 >= len(문맥):
                break
        else:
            폭 = 위치 - 첫 + 1
            최선 = 폭 if 최선 is None else min(최선, 폭)
    return 최선


def 정규분해(태그: str, 문맥: tuple[str, ...]) -> tuple[tuple[str, ...] | None, int | None]:
    후보들: list[tuple[int, int, tuple[str, ...]]] = []
    for 부품 in 분할후보(태그, set(문맥)):
        폭 = 최소순서폭(문맥, 부품)
        if 폭 is not None:
            후보들.append((폭, len(부품), 부품))
    if not 후보들:
        return None, None
    폭, _, 부품 = min(후보들)
    return 부품, 폭


def 문서행(문서: dict[str, Any]) -> tuple[list[태그행], set[str]]:
    원문 = 문서문자열(문서)
    문서해시 = 문자열해시(re.sub(r"\s+", " ", 원문).strip())
    앞어절: list[str] = []
    행들: list[태그행] = []
    for 단락 in 문서.get("paragraph", []):
        문자열 = str(단락.get("form") or "")
        시작 = 0
        for 일치 in 해시표지.finditer(문자열):
            앞어절.extend(일반어절.findall(문자열[시작 : 일치.start()]))
            원태그 = 일치.group()[1:]
            if 2 <= len(원태그) <= 40 and 순한글.fullmatch(원태그):
                문맥 = tuple(앞어절[-문맥폭:])
                부품, 폭 = 정규분해(원태그, 문맥)
                행들.append(태그행(문서해시, 원태그, 부품, 폭, 문맥))
            시작 = 일치.end()
        앞어절.extend(일반어절.findall(문자열[시작:]))
    return 행들, {문서해시}


def 주소감사(행들: list[태그행]) -> dict[str, int]:
    주소대낱말: dict[bytes, str] = {}
    충돌 = 왕복 = 출력오류 = 0
    for 행 in 행들:
        if 행.부품 is None:
            continue
        복원부품: list[str] = []
        for 낱말 in set(행.문맥) | set(행.부품):
            try:
                주소 = g137.word_address(낱말)
                앞 = 주소대낱말.setdefault(주소, 낱말)
                if 앞 != 낱말:
                    충돌 += 1
                복원 = g137.restore_word(주소)
                if 복원 != 낱말:
                    왕복 += 1
                if 낱말 in 행.부품:
                    복원부품.append(낱말)
            except Exception:
                왕복 += 1
        try:
            실제 = "".join(g137.restore_word(g137.word_address(x)) for x in 행.부품)
        except Exception:
            출력오류 += 1
        else:
            if 실제 != 행.태그:
                출력오류 += 1
    return {"주소충돌": 충돌, "왕복오류": 왕복, "출력직렬화오류": 출력오류}


def 자기시험() -> dict[str, Any]:
    문맥목록 = ["원팬", "요리를", "파스타"]
    문맥튜플 = tuple(문맥목록)
    부품, 폭 = 정규분해("원팬파스타", 문맥튜플)
    주소 = g137.word_address("원팬")
    통과 = (
        isinstance(문맥목록, list)
        and isinstance(문맥튜플, tuple)
        and 부품 == ("원팬", "파스타")
        and 폭 == 3
        and g137.restore_word(주소) == "원팬"
    )
    return {"통과": 통과, "목록형": type(문맥목록).__name__, "튜플형": type(문맥튜플).__name__}


def 실행(최대바이트: int) -> dict[str, Any]:
    시작시각 = time.perf_counter()
    행들: list[태그행] = []
    처리바이트 = 0
    처리문서 = 0
    전체비압축 = 0
    사용멤버: list[str] = []
    with zipfile.ZipFile(자료경로) as z:
        JSON멤버 = [i for i in z.infolist() if i.filename.lower().endswith(".json")]
        전체비압축 = sum(i.file_size for i in JSON멤버)
        끝 = False
        for 멤버 in JSON멤버:
            원본 = json.load(z.open(멤버))
            사용멤버.append(멤버.filename)
            for 문서 in 원본.get("document", []):
                크기 = 문서바이트(문서)
                if 처리문서 and 처리바이트 + 크기 > 최대바이트:
                    끝 = True
                    break
                새행, _ = 문서행(문서)
                행들.extend(새행)
                처리바이트 += 크기
                처리문서 += 1
                if time.perf_counter() - 시작시각 > 최대초:
                    끝 = True
                    break
            if 끝:
                break

    학습행 = [행 for 행 in 행들 if int(행.문서해시, 16) % 3 != 0]
    시험행 = [행 for 행 in 행들 if int(행.문서해시, 16) % 3 == 0]
    학습태그 = {행.태그 for 행 in 학습행}
    학습부품열 = {행.부품 for 행 in 학습행 if 행.부품 is not None}
    엄격미본 = [행 for 행 in 시험행 if 행.태그 not in 학습태그]
    계약행 = [행 for 행 in 엄격미본 if 행.부품 is not None and 행.부품 not in 학습부품열]
    계약률 = len(계약행) / max(len(엄격미본), 1)

    학습문서 = {행.문서해시 for 행 in 학습행}
    시험문서 = {행.문서해시 for 행 in 시험행}
    주소 = 주소감사(계약행)
    자체 = 자기시험()
    시간 = time.perf_counter() - 시작시각
    입력통과 = (
        처리바이트 < 전체비압축 * 0.01
        and 시간 <= 최대초
        and len(계약행) >= 128
        and 계약률 >= 0.20
        and len(학습문서 & 시험문서) == 0
        and all(v == 0 for v in 주소.values())
        and 자체["통과"]
    )
    예시 = [
        {"태그": 행.태그, "부품": list(행.부품 or ()), "최소폭": 행.최소폭}
        for 행 in 계약행[:24]
    ]
    return {
        "코드버전": 코드버전,
        "판정": "HASHTAG_TARGET_INFORMATION_GATE_PASS" if 입력통과 else "HASHTAG_TARGET_INFORMATION_COVERAGE_STOP",
        "score_opened": False,
        "입력계약통과": 입력통과,
        "자료": {
            "경로": str(자료경로), "사용멤버": 사용멤버,
            "처리문서": 처리문서, "처리바이트": 처리바이트,
            "전체JSON비압축바이트": 전체비압축,
            "처리비율": 처리바이트 / max(전체비압축, 1),
        },
        "행": {
            "전체순한글태그": len(행들), "학습": len(학습행), "시험": len(시험행),
            "엄격미본전체태그": len(엄격미본), "엄격미본계약행": len(계약행),
            "입력정보계약률": 계약률,
            "학습전체태그누출": sum(행.태그 in 학습태그 for 행 in 계약행),
            "학습부품열누출": sum(행.부품 in 학습부품열 for 행 in 계약행),
            "문서SHA교집합": len(학습문서 & 시험문서),
        },
        "주소감사": 주소,
        "자료형자기시험": 자체,
        "예시": 예시,
        "벽시계초": 시간,
        "학습성능점수": "NOT_OPENED_INPUT_GATE_FIRST",
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--max-bytes", type=int, default=처리상한)
    p.add_argument("--output", type=Path, default=기본출력)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    최대 = min(args.max_bytes, 1_000_000) if args.smoke else args.max_bytes
    결과 = 실행(최대)
    결과["코드_SHA256"] = 파일해시(Path(__file__))
    결과["카드_SHA256"] = 파일해시(카드경로)
    원자JSON(결과, args.output)
    print(json.dumps(결과, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
