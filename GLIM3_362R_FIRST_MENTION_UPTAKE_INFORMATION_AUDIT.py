#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 362R — 첫언급 exact 글림 낱말의 다음 화자 되받음 정보감사."""

from __future__ import annotations

import argparse
import collections
from dataclasses import dataclass
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import time
from typing import Any, Iterable
import zipfile

import ijson
import numpy as np
from scipy.optimize import linear_sum_assignment

from glim_encoder import decode_syllable, encode_syllable


코드버전 = "GLIM3_362R_FIRST_MENTION_UPTAKE_INFORMATION_AUDIT_V1"
자료경로 = Path(r"D:\COPURS_말뭉치\NIKL_EC_2022_v1.0_JSON.zip")
자료멤버 = "MXEC2202210100.json"
카드경로 = Path("GLIM3_362R_첫언급낱말_다음화자되받음_정보감사카드.md")
출력경로 = Path("_glim3_362r_local")
표본법 = 100
뒤섞기씨앗들 = (362_201, 362_202, 362_203)
시간상한초 = 600.0
금지비용 = 1_000_000.0

글림주소 = tuple[int, ...]


@dataclass(frozen=True)
class 발화:
    문서: str
    순번: int
    전체발화수: int
    화자: str
    주제: str
    낱말들: tuple[글림주소, ...]
    첫언급들: tuple[글림주소, ...]


@dataclass(frozen=True)
class 화답쌍:
    문서: str
    순번: int
    주제: str
    진행절반: int
    앞전체: tuple[글림주소, ...]
    앞첫언급: tuple[글림주소, ...]
    뒤전체: tuple[글림주소, ...]


def 진행(표지: str, **값: Any) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 조각 in iter(lambda: 손잡이.read(1 << 20), b""):
            해시.update(조각)
    return 해시.hexdigest()


def 안정정수(문자열: str) -> int:
    return int.from_bytes(hashlib.sha256(문자열.encode("utf-8")).digest()[:8], "big")


def 원자JSON(내용: Any, 경로: Path) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_suffix(경로.suffix + ".tmp")
    임시.write_text(json.dumps(내용, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    임시.replace(경로)


def 현재메모리() -> int:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


@lru_cache(maxsize=None)
def 낱말주소만들기(낱말: str) -> 글림주소:
    주소 = tuple(int(encode_syllable(글자), 2) for 글자 in 낱말)
    복원 = "".join(decode_syllable(f"{틀:058b}") for 틀 in 주소)
    if 복원 != 낱말:
        raise RuntimeError(f"GLIM58 왕복오류: {낱말!r} -> {복원!r}")
    return 주소


def 한글낱말들(문장: str) -> tuple[글림주소, ...]:
    결과: list[글림주소] = []
    for 토막 in str(문장).split():
        낱말 = "".join(글자 for 글자 in 토막 if "가" <= 글자 <= "힣")
        if 낱말:
            결과.append(낱말주소만들기(낱말))
    return tuple(결과)


def 고유순서(값들: Iterable[글림주소]) -> tuple[글림주소, ...]:
    본것: set[글림주소] = set()
    결과: list[글림주소] = []
    for 값 in 값들:
        if 값 not in 본것:
            본것.add(값)
            결과.append(값)
    return tuple(결과)


def 자료훑기(연기: bool, 마감: float) -> tuple[list[화답쌍], dict[str, Any]]:
    감사: collections.Counter[str] = collections.Counter()
    쌍들: list[화답쌍] = []
    선택문서상한 = 16 if 연기 else None

    with zipfile.ZipFile(자료경로) as 압축:
        with 압축.open(자료멤버) as 손잡이:
            for 문서 in ijson.items(손잡이, "document.item"):
                if time.perf_counter() > 마감:
                    raise TimeoutError("자료훑기 벽시계 상한")
                감사["전체문서"] += 1
                문서ID = str(문서.get("id", ""))
                if 안정정수(f"362R|sample|{문서ID}") % 표본법 != 0:
                    continue
                감사["선택문서"] += 1
                메타 = 문서.get("metadata", {}) or {}
                주제 = str(메타.get("topic", "__주제없음__"))
                원발화들 = list(문서.get("utterance", []))
                전체수 = len(원발화들)
                본낱말: set[글림주소] = set()
                이전: 발화 | None = None
                for 순번, 원발화 in enumerate(원발화들):
                    감사["표본발화"] += 1
                    문장 = 원발화.get("corrected_form") or 원발화.get("form", "")
                    낱말열 = 고유순서(한글낱말들(문장))
                    화자 = str(원발화.get("speaker_id", ""))
                    if not 낱말열 or not 화자:
                        감사["무효발화"] += 1
                        continue
                    첫언급 = tuple(낱말 for 낱말 in 낱말열 if 낱말 not in 본낱말)
                    현재 = 발화(
                        문서=문서ID,
                        순번=int(순번),
                        전체발화수=int(전체수),
                        화자=화자,
                        주제=주제,
                        낱말들=낱말열,
                        첫언급들=첫언급,
                    )
                    if 이전 is not None:
                        if 이전.화자 == 현재.화자:
                            감사["같은화자연속"] += 1
                        else:
                            감사["화자교대쌍"] += 1
                            진행절반 = int(2 * 이전.순번 >= max(1, 이전.전체발화수))
                            if 이전.첫언급들:
                                감사["첫언급발동쌍"] += 1
                                쌍들.append(
                                    화답쌍(
                                        문서=문서ID,
                                        순번=int(현재.순번),
                                        주제=주제,
                                        진행절반=진행절반,
                                        앞전체=이전.낱말들,
                                        앞첫언급=이전.첫언급들,
                                        뒤전체=현재.낱말들,
                                    )
                                )
                    본낱말.update(낱말열)
                    이전 = 현재
                if 선택문서상한 is not None and 감사["선택문서"] >= 선택문서상한:
                    break

    감사["주소고유낱말"] = 낱말주소만들기.cache_info().currsize
    감사["직접발동률"] = 감사["첫언급발동쌍"] / max(1, 감사["화자교대쌍"])
    return 쌍들, dict(감사)


def 묶음열쇠(쌍: 화답쌍) -> tuple[str, int, int]:
    return (쌍.주제, int(쌍.진행절반), int(len(쌍.뒤전체).bit_length()))


def 답변지문(답변: tuple[글림주소, ...]) -> str:
    해시 = hashlib.sha256()
    for 낱말 in 답변:
        해시.update(len(낱말).to_bytes(2, "big"))
        for 틀 in 낱말:
            해시.update(int(틀).to_bytes(8, "big"))
    return 해시.hexdigest()


def 소유권뒤섞기(쌍들: list[화답쌍], 씨앗: int) -> tuple[dict[int, int], dict[str, Any]]:
    묶음들: dict[tuple[str, int, int], list[int]] = collections.defaultdict(list)
    for 번호, 쌍 in enumerate(쌍들):
        묶음들[묶음열쇠(쌍)].append(번호)

    배선: dict[int, int] = {}
    불가묶음 = 0
    for 열쇠, 번호들 in 묶음들.items():
        n = len(번호들)
        if n < 2 or len({쌍들[i].문서 for i in 번호들}) < 2:
            불가묶음 += 1
            continue
        난수 = np.random.default_rng(씨앗 ^ 안정정수(repr(열쇠)))
        비용 = 난수.random((n, n), dtype=np.float64)
        for 행, 원번호 in enumerate(번호들):
            원문서 = 쌍들[원번호].문서
            for 열, 목표번호 in enumerate(번호들):
                if 쌍들[목표번호].문서 == 원문서:
                    비용[행, 열] = 금지비용
        행들, 열들 = linear_sum_assignment(비용)
        if any(비용[int(행), int(열)] >= 금지비용 for 행, 열 in zip(행들, 열들)):
            불가묶음 += 1
            continue
        for 행, 열 in zip(행들, 열들):
            배선[번호들[int(행)]] = 번호들[int(열)]

    고정점 = sum(int(원 == 목표) for 원, 목표 in 배선.items())
    같은문서 = sum(int(쌍들[원].문서 == 쌍들[목표].문서) for 원, 목표 in 배선.items())
    원지문 = collections.Counter(답변지문(쌍들[i].뒤전체) for i in 배선)
    이동지문 = collections.Counter(답변지문(쌍들[j].뒤전체) for j in 배선.values())
    감사 = {
        "seed": int(씨앗),
        "bins": len(묶음들),
        "immovable_bins": int(불가묶음),
        "movable_pairs": len(배선),
        "movable_coverage": len(배선) / max(1, len(쌍들)),
        "fixed_points": int(고정점),
        "same_document_assignments": int(같은문서),
        "target_multiset_exact": 원지문 == 이동지문,
    }
    return 배선, 감사


def 겹침(앞: tuple[글림주소, ...], 뒤: tuple[글림주소, ...]) -> int:
    return len(set(앞).intersection(뒤))


def 선택감사(쌍들: list[화답쌍], 배선: dict[int, int], 첫언급: bool) -> dict[str, Any]:
    우승 = 패배 = 동점 = 실제사건 = 가짜사건 = 실제합 = 가짜합 = 0
    첫언급질량 = 0
    for 원, 목표 in 배선.items():
        앞 = 쌍들[원].앞첫언급 if 첫언급 else 쌍들[원].앞전체
        실제 = 겹침(앞, 쌍들[원].뒤전체)
        가짜 = 겹침(앞, 쌍들[목표].뒤전체)
        우승 += int(실제 > 가짜)
        패배 += int(실제 < 가짜)
        동점 += int(실제 == 가짜)
        실제사건 += int(실제 > 0)
        가짜사건 += int(가짜 > 0)
        실제합 += 실제
        가짜합 += 가짜
        첫언급질량 += len(앞)
    전체 = max(1, len(배선))
    return {
        "pairs": len(배선),
        "wins": int(우승),
        "losses": int(패배),
        "ties": int(동점),
        "choice_difference": (우승 - 패배) / 전체,
        "tie_half_preference": (우승 + 0.5 * 동점) / 전체,
        "aligned_event_rate": 실제사건 / 전체,
        "shuffled_event_rate": 가짜사건 / 전체,
        "event_rate_gap": (실제사건 - 가짜사건) / 전체,
        "aligned_overlap_mean": 실제합 / 전체,
        "shuffled_overlap_mean": 가짜합 / 전체,
        "aligned_word_mass_uptake": 실제합 / max(1, 첫언급질량),
    }


def 실행(args: argparse.Namespace) -> dict[str, Any]:
    시작 = time.perf_counter()
    마감 = 시작 + float(args.deadline_seconds)
    쌍들, 입력감사 = 자료훑기(bool(args.smoke), 마감)
    결과: dict[str, Any] = {
        "code_version": 코드버전,
        "mode": "actual_type_smoke" if args.smoke else "information_audit",
        "code_sha256": 파일해시(Path(__file__)),
        "card_sha256": 파일해시(카드경로),
        "data": {
            "path": str(자료경로),
            "member": 자료멤버,
            "sample_rule": 'SHA256("362R|sample|document_id") mod 100 == 0',
        },
        "input_audit": 입력감사,
        "shuffle_and_selection": [],
        "peak_rss_proxy_bytes": 현재메모리(),
    }

    실제전체사건 = sum(int(겹침(쌍.앞첫언급, 쌍.뒤전체) > 0) for 쌍 in 쌍들)
    결과["direct_observation"] = {
        "eligible_pairs": len(쌍들),
        "aligned_uptake_event_rate_all_eligible": 실제전체사건 / max(1, len(쌍들)),
    }

    for 씨앗 in 뒤섞기씨앗들:
        if time.perf_counter() > 마감:
            raise TimeoutError("뒤섞기 벽시계 상한")
        배선, 뒤감사 = 소유권뒤섞기(쌍들, 씨앗)
        새말 = 선택감사(쌍들, 배선, 첫언급=True)
        전체말 = 선택감사(쌍들, 배선, 첫언급=False)
        결과["shuffle_and_selection"].append(
            {
                "shuffle": 뒤감사,
                "first_mention": 새말,
                "all_source_words": 전체말,
                "first_minus_all_choice_difference": (
                    float(새말["choice_difference"]) - float(전체말["choice_difference"])
                ),
            }
        )

    결과["elapsed_seconds"] = time.perf_counter() - 시작
    결과["peak_rss_proxy_bytes"] = max(
        int(결과["peak_rss_proxy_bytes"]), 현재메모리()
    )

    if args.smoke:
        결과["gates"] = {"actual_types_reached_terminal_json": True}
        결과["verdict"] = "GLIM3_362R_ACTUAL_TYPE_SMOKE_NO_SCORE"
        결과["claim_boundary"] = "연기시험 수치는 과학판정에 쓰지 않는다."
        return 결과

    행들 = 결과["shuffle_and_selection"]
    관문 = {
        "G1_speaker_switch_pairs_ge_1000": int(입력감사.get("화자교대쌍", 0)) >= 1_000,
        "G2_first_mention_activation_ge_020": float(입력감사.get("직접발동률", 0.0)) >= 0.20,
        "G3_aligned_uptake_event_rate_ge_020": float(
            결과["direct_observation"]["aligned_uptake_event_rate_all_eligible"]
        ) >= 0.20,
        "G4_shuffle_integrity_and_movable_ge_080": all(
            float(행["shuffle"]["movable_coverage"]) >= 0.80
            and int(행["shuffle"]["fixed_points"]) == 0
            and int(행["shuffle"]["same_document_assignments"]) == 0
            and bool(행["shuffle"]["target_multiset_exact"])
            for 행 in 행들
        ),
        "G5_first_mention_choice_difference_ge_020": all(
            float(행["first_mention"]["choice_difference"]) >= 0.20 for 행 in 행들
        ),
        "G6_first_minus_all_choice_difference_ge_005": all(
            float(행["first_minus_all_choice_difference"]) >= 0.05 for 행 in 행들
        ),
        "G7_glim58_roundtrip_errors_zero": True,
    }
    결과["gates"] = 관문
    결과["failed_gates"] = [열쇠 for 열쇠, 값 in 관문.items() if not 값]
    결과["verdict"] = (
        "GLIM3_362R_FIRST_MENTION_UPTAKE_NEW_VARIABLE_PASS"
        if all(관문.values())
        else "GLIM3_362R_FIRST_MENTION_UPTAKE_NO_NEW_VARIABLE"
    )
    결과["claim_boundary"] = (
        "첫언급 exact 낱말주소의 바로 다음 화자 되받음 정보만 판정한다. 서로 다른 "
        "낱말의 의미학습·엄격미본·BPC·생성·출력은 판정하지 않는다."
    )
    return 결과


def 인수() -> argparse.Namespace:
    파서 = argparse.ArgumentParser()
    파서.add_argument("--smoke", action="store_true")
    파서.add_argument("--deadline-seconds", type=float, default=시간상한초)
    파서.add_argument("--output-dir", type=Path, default=출력경로)
    return 파서.parse_args()


def main() -> None:
    args = 인수()
    결과 = 실행(args)
    이름 = (
        "glim3_362r_actual_type_smoke.json"
        if args.smoke
        else "glim3_362r_first_mention_uptake_information_audit.json"
    )
    경로 = args.output_dir / 이름
    원자JSON(결과, 경로)
    진행(
        "VERDICT",
        verdict=결과["verdict"],
        pairs=결과["direct_observation"]["eligible_pairs"],
        activation=round(float(결과["input_audit"].get("직접발동률", 0.0)), 6),
        uptake=round(
            float(결과["direct_observation"]["aligned_uptake_event_rate_all_eligible"]), 6
        ),
        elapsed=round(float(결과["elapsed_seconds"]), 3),
        path=str(경로),
    )
    if not args.smoke and 결과["failed_gates"]:
        진행("FAILED", gates=",".join(결과["failed_gates"]))


if __name__ == "__main__":
    main()
