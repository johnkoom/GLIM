#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 358A — 352P 화답관계를 겹치지 않는 10% 자연문서에서 처음 채점한다.

새 의미식은 만들지 않는다. 352P의 실제 자료형·학습식·대조군·성능문턱을 그대로
재사용하고, 성능을 한 번도 열지 않은 관계종류에 독립 문서를 공급한다.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any


코드버전 = "GLIM3_358A_DIALOGUE_REPLY_PROMOTION_V1"
기반파일 = Path(__file__).with_name("GLIM3_352P_DIALOGUE_REPLY_BOUNDARY_LEARNING.py")
카드경로 = Path(__file__).with_name("GLIM3_358A_화답경계_10퍼센트_독립승격카드.md")
결과경로 = Path(__file__).with_name("_glim3_358a_local") / "glim3_358a_dialogue_reply_promotion_results.json"


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        while True:
            조각 = 손잡이.read(1 << 20)
            if not 조각:
                break
            해시.update(조각)
    return 해시.hexdigest()


def 원자JSON(내용: Any, 경로: Path) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_suffix(경로.suffix + ".tmp")
    임시.write_text(json.dumps(내용, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    임시.replace(경로)


def 기반읽기():
    명세 = importlib.util.spec_from_file_location("glim3_352p_for_358a", 기반파일)
    모듈 = importlib.util.module_from_spec(명세)
    assert 명세.loader is not None
    명세.loader.exec_module(모듈)
    return 모듈


def 옛표본교집합검사(모듈) -> dict[str, int]:
    """mod100==0과 mod10==1은 교집합이 없음을 전 문서 ID에서 실제로도 센다."""
    import ijson
    import zipfile

    옛수 = 새수 = 교집합 = 전체 = 0
    with zipfile.ZipFile(모듈.자료경로) as 압축:
        with 압축.open(모듈.자료멤버) as 손잡이:
            for 문서 in ijson.items(손잡이, "document.item"):
                전체 += 1
                문서ID = str(문서.get("id", ""))
                값 = 모듈.해시정수(f"352P|sample|{문서ID}")
                옛것 = 값 % 100 == 0
                새것 = 값 % 10 == 1
                옛수 += int(옛것)
                새수 += int(새것)
                교집합 += int(옛것 and 새것)
    return {"all_documents": 전체, "old_1pct_documents": 옛수,
            "new_10pct_documents": 새수, "intersection": 교집합}


def 실행(연기시험: bool = False):
    모듈 = 기반읽기()

    # 352P가 채점하지 못한 식을 그대로 두고, 옛 1%와 수학적으로 겹치지 않는
    # mod10==1 문서만 쓴다. 질의수·빈도·세 대조씨앗·모든 문턱은 바꾸지 않는다.
    모듈.코드버전 = 코드버전
    모듈.카드경로 = 카드경로
    실제결과경로 = (
        결과경로.with_name("glim3_358a_actual_type_smoke_results.json")
        if 연기시험 else 결과경로
    )
    모듈.결과경로 = 실제결과경로
    # 연기시험은 옛 352P(mod100==0), 공식 358A(mod10==1) 양쪽과 겹치지 않는
    # mod100==2 한 칸을 쓴다. 자료형·분할·학습식·대조·채점은 공식판과 같다.
    모듈.표본법 = 100 if 연기시험 else 10
    모듈.표본나머지 = 2 if 연기시험 else 1
    모듈.시간상한초 = 600.0
    모듈.메모리상한 = 3 * 1024**3

    교집합감사 = 옛표본교집합검사(모듈)
    if 교집합감사["intersection"] != 0:
        raise RuntimeError("352P 1%와 358A 10% 문서가 겹침")

    결과 = 모듈.실행()
    원판정 = str(결과.get("verdict", ""))
    판정표 = {
        "GLIM3_352P_DIALOGUE_REPLY_BOUNDARY_PASS": "GLIM3_358A_DIALOGUE_REPLY_RELATION_PASS",
        "GLIM3_352P_DIALOGUE_REPLY_BOUNDARY_FAIL": "GLIM3_358A_DIALOGUE_REPLY_RELATION_FAIL",
        "GLIM3_352P_DIALOGUE_REPLY_NO_SCORE_DIRECT": "GLIM3_358A_DIALOGUE_REPLY_NO_SCORE_DIRECT",
    }
    if 원판정 not in 판정표:
        raise RuntimeError(f"알 수 없는 기반판정: {원판정}")

    결과["verdict"] = 판정표[원판정]
    if 연기시험:
        결과["verdict"] = (
            "GLIM3_358A_ACTUAL_TYPE_SMOKE_PASS"
            if 원판정 == "GLIM3_352P_DIALOGUE_REPLY_BOUNDARY_PASS"
            else "GLIM3_358A_ACTUAL_TYPE_SMOKE_NO_SCORE"
            if 원판정 == "GLIM3_352P_DIALOGUE_REPLY_NO_SCORE_DIRECT"
            else "GLIM3_358A_ACTUAL_TYPE_SMOKE_SCIENTIFIC_FAIL"
        )
    결과["base_verdict"] = 원판정
    결과["code_version"] = 코드버전
    결과["independence_audit"] = 교집합감사
    결과["source"]["wrapper_sha256"] = 파일해시(Path(__file__))
    결과["source"]["base_352p_sha256"] = 파일해시(기반파일)
    결과["source"]["card_sha256"] = 파일해시(카드경로)
    결과["configuration"]["old_sample_excluded_by_modular_arithmetic"] = True
    결과["claim_boundary"] = (
        "옛 352P 1%와 문서교집합 0인 새 10% 일상대화에서, 같은 화답관계 학습식의 "
        "첫 엄격미본 성능만 판정했다. 일반문서·자유생성·BPC·packed-XNOR 증거가 아니다."
    )
    결과["smoke"] = bool(연기시험)
    원자JSON(결과, 실제결과경로)
    print(
        f"[VERDICT] verdict={결과['verdict']} "
        f"queries={결과['queries']['queries']} "
        f"elapsed={결과['elapsed_seconds']:.3f} path={실제결과경로}",
        flush=True,
    )
    return 결과


if __name__ == "__main__":
    방식 = argparse.ArgumentParser()
    방식.add_argument("--smoke", action="store_true", help="공식문서와 겹치지 않는 1% 실제자료형 종단 연기시험")
    인수 = 방식.parse_args()
    실행(연기시험=인수.smoke)
