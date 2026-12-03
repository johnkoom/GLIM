#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 344P — 같은 글몸을 문맥별 복제상태로 가르는 자연문 직접판."""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import time
from array import array
from pathlib import Path
from typing import Any, Iterable


작업공간 = Path(__file__).resolve().parent
지원경로 = 작업공간 / "GLIM3_343P_미래등가_예측상태_직접판.py"
명세 = importlib.util.spec_from_file_location("glim3_343p_support", 지원경로)
if 명세 is None or 명세.loader is None:
    raise RuntimeError("343P 정수·GLIM 지원모듈을 읽을 수 없음")
지원 = importlib.util.module_from_spec(명세)
명세.loader.exec_module(지원)

코드버전 = "GLIM3_344P_CONTEXT_CLONED_GLIM_STATES_V1"
기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기본카드 = 작업공간 / "GLIM3_344P_문맥복제_글몸상태_직접판카드.md"
기본출력 = 작업공간 / "_glim3_344p_local"
한글시작 = 지원.한글시작
한글수 = 지원.한글수
기호폭 = 지원.기호폭
기호마스크 = 지원.기호마스크
Q = 지원.Q


class 실험오류(RuntimeError):
    pass


class 예산미달(실험오류):
    pass


def 진행(표지: str, **값: Any) -> None:
    내용 = " ".join(f"{키}={값[키]}" for 키 in sorted(값))
    print(f"[{표지}] {내용}", flush=True)


def 파일해시(경로: Path) -> str:
    return 지원.파일해시(경로)


def 원자JSON쓰기(경로: Path, 내용: dict[str, Any]) -> str:
    return 지원.원자JSON쓰기(경로, 내용)


def 삼항열쇠(앞: int, 현재: int, 다음글몸: int) -> int:
    return (((앞 << 기호폭) | 현재) << 기호폭) | 다음글몸


def 문맥열쇠(앞: int, 현재: int) -> int:
    return (앞 << 기호폭) | 현재


def 삼항풀기(열쇠: int) -> tuple[int, int, int]:
    다음글몸 = 열쇠 & 기호마스크
    문맥 = 열쇠 >> 기호폭
    return 문맥 >> 기호폭, 문맥 & 기호마스크, 다음글몸


def 상태열쇠(현재: int, 미래: int) -> int:
    return (현재 << 기호폭) | 미래


def 한글번호열(문장: str) -> array:
    결과 = array("H")
    for 글자 in 문장:
        번호 = ord(글자) - 한글시작
        if 0 <= 번호 < 한글수:
            결과.append(번호)
    return 결과


def 삼항열(열: array) -> Iterable[tuple[int, int, int]]:
    return zip(열, 열[1:], 열[2:])


def 자료읽기(경로: Path, 바이트한도: int, 시간한도: float) -> dict[str, Any]:
    시작 = time.perf_counter()
    삼항 = [collections.Counter() for _ in range(5)]
    문맥 = [collections.Counter() for _ in range(5)]
    현재다음 = [collections.Counter() for _ in range(5)]
    현재합 = [collections.Counter() for _ in range(5)]
    다음횟수 = [collections.Counter() for _ in range(5)]
    문서해시 = [set() for _ in range(5)]
    C문서: list[tuple[str, array]] = []
    읽은바이트 = 0
    행수 = 0
    with 경로.open("rb") as 파일:
        while 읽은바이트 < 바이트한도:
            원시 = 파일.readline()
            if not 원시:
                break
            읽은바이트 += len(원시)
            행수 += 1
            if time.perf_counter() - 시작 > 시간한도:
                raise 예산미달("자료읽기 중 벽시계 한도")
            정규 = 원시.strip()
            if not 정규:
                continue
            해시원시 = hashlib.sha256(정규).digest()
            접기 = 해시원시[0] % 5
            해시 = hashlib.sha256(정규).hexdigest()
            문서해시[접기].add(해시)
            열 = 한글번호열(정규.decode("utf-8", errors="ignore"))
            if len(열) < 3:
                continue
            if 접기 == 4:
                C문서.append((해시, 열))
            for 앞, 현재, 다음글몸 in 삼항열(열):
                삼항[접기][삼항열쇠(앞, 현재, 다음글몸)] += 1
                문맥[접기][문맥열쇠(앞, 현재)] += 1
                현재다음[접기][지원.쌍열쇠(현재, 다음글몸)] += 1
                현재합[접기][현재] += 1
                다음횟수[접기][다음글몸] += 1
    교집합 = 0
    for i in range(5):
        for j in range(i + 1, 5):
            교집합 += len(문서해시[i] & 문서해시[j])
    return {
        "triples": 삼항,
        "contexts": 문맥,
        "current_next": 현재다음,
        "current_total": 현재합,
        "nexts": 다음횟수,
        "doc_hashes": 문서해시,
        "c_docs": C문서,
        "read_bytes": 읽은바이트,
        "lines": 행수,
        "split_docs": [len(x) for x in 문서해시],
        "split_triples": [sum(x.values()) for x in 삼항],
        "doc_hash_intersections": 교집합,
    }


def 최빈표(삼항: collections.Counter[int]) -> dict[int, tuple[int, int]]:
    결과: dict[int, tuple[int, int]] = {}
    for 열쇠, 횟수 in 삼항.items():
        앞, 현재, 다음글몸 = 삼항풀기(열쇠)
        문맥 = 문맥열쇠(앞, 현재)
        기존 = 결과.get(문맥)
        if 기존 is None or 횟수 > 기존[1] or (횟수 == 기존[1] and 다음글몸 < 기존[0]):
            결과[문맥] = (다음글몸, 횟수)
    return 결과


def 복제제안(자료: dict[str, Any], 최소지지: int) -> dict[int, int]:
    최빈1 = 최빈표(자료["triples"][0])
    최빈2 = 최빈표(자료["triples"][1])
    제안: dict[int, int] = {}
    for 문맥 in sorted(최빈1.keys() & 최빈2.keys()):
        if 자료["contexts"][0][문맥] < 최소지지 or 자료["contexts"][1][문맥] < 최소지지:
            continue
        if 최빈1[문맥][0] == 최빈2[문맥][0]:
            현재 = 문맥 & 기호마스크
            제안[문맥] = 상태열쇠(현재, 최빈1[문맥][0])
    구성원 = collections.Counter(제안.values())
    return {문맥: 상태 for 문맥, 상태 in 제안.items() if 구성원[상태] >= 2}


def 삼항행표(삼항: collections.Counter[int], 사상: dict[int, int] | None = None) -> tuple[dict[int, collections.Counter[int]], collections.Counter[int]]:
    행들: dict[int, collections.Counter[int]] = {}
    합계 = collections.Counter()
    for 열쇠, 횟수 in 삼항.items():
        앞, 현재, 다음글몸 = 삼항풀기(열쇠)
        문맥 = 문맥열쇠(앞, 현재)
        행 = 사상.get(문맥) if 사상 is not None else 문맥
        if 행 is None:
            continue
        행들.setdefault(행, collections.Counter())[다음글몸] += 횟수
        합계[행] += 횟수
    return 행들, 합계


def 확률분수(행: collections.Counter[int] | None, 합계: int, 기호: int,
         무문맥: collections.Counter[int], 무문맥합: int) -> tuple[int, int]:
    바닥분자 = 2 * 무문맥.get(기호, 0) + 1
    바닥분모 = 2 * 무문맥합 + 한글수
    if 행 is None:
        return 바닥분자, 바닥분모
    return 행.get(기호, 0) * 바닥분모 + 바닥분자, (합계 + 1) * 바닥분모


def 반례분리(자료: dict[str, Any], 제안: dict[int, int]) -> tuple[dict[int, int], dict[str, int]]:
    학습 = 자료["triples"][2]
    반례 = 자료["triples"][3]
    무문맥 = 자료["nexts"][2]
    무문맥합 = sum(무문맥.values())
    정확행, 정확합 = 삼항행표(학습)
    상태행, 상태합 = 삼항행표(학습, 제안)
    반례행, 반례합 = 삼항행표(반례)
    분리: set[int] = set()
    비교 = 0
    for 문맥, 상태 in 제안.items():
        사건 = 반례행.get(문맥)
        if 사건 is None or 반례합.get(문맥, 0) < 4:
            continue
        비교 += 1
        정확손실 = 0
        상태손실 = 0
        for 다음글몸, 횟수 in 사건.items():
            n, d = 확률분수(정확행.get(문맥), 정확합.get(문맥, 0), 다음글몸, 무문맥, 무문맥합)
            정확손실 += 횟수 * 지원.부호손실Q16(n, d)
            n, d = 확률분수(상태행.get(상태), 상태합.get(상태, 0), 다음글몸, 무문맥, 무문맥합)
            상태손실 += 횟수 * 지원.부호손실Q16(n, d)
        if 정확손실 + 116 * Q < 상태손실:
            분리.add(문맥)
    동결 = {문맥: 상태 for 문맥, 상태 in 제안.items() if 문맥 not in 분리}
    구성원 = collections.Counter(동결.values())
    동결 = {문맥: 상태 for 문맥, 상태 in 동결.items() if 구성원[상태] >= 2}
    return 동결, {
        "compared_contexts": 비교,
        "split_contexts": len(분리),
        "surviving_contexts": len(동결),
        "surviving_clone_states": len(set(동결.values())),
    }


def 지지도칸(값: int) -> int:
    return max(0, 값.bit_length() - 1)


def 복제뒤섞기(동결: dict[int, int], 지지: collections.Counter[int]) -> tuple[dict[int, int], float, float]:
    칸들: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    for 문맥 in 동결:
        현재 = 문맥 & 기호마스크
        칸들[(현재, 지지도칸(지지.get(문맥, 0)))].append(문맥)
    결과 = dict(동결)
    가능차이 = 0
    for 문맥들 in 칸들.values():
        문맥들.sort(key=lambda x: (동결[x], x))
        표지들 = [동결[x] for x in 문맥들]
        최다 = max(collections.Counter(표지들).values(), default=0)
        가능차이 += min(len(문맥들), 2 * (len(문맥들) - 최다))
        if len(문맥들) >= 2 and len(set(표지들)) >= 2:
            # 중복표지가 있어도 가능한 고정점을 최소화하는 원형 이동이다.
            이동표지 = 표지들[최다:] + 표지들[:최다]
            for 문맥, 표지 in zip(문맥들, 이동표지):
                결과[문맥] = 표지
    차이 = sum(결과[x] != 동결[x] for x in 동결) / max(1, len(동결))
    return 결과, 차이, 가능차이 / max(1, len(동결))


def 최상위(행: collections.Counter[int] | None, 합계: int,
        무문맥: collections.Counter[int], 무문맥합: int, 바닥후보: list[int]) -> int:
    후보 = set(바닥후보)
    if 행:
        후보.update(행)
    최고 = -1
    최고n = -1
    최고d = 1
    for 기호 in 후보:
        n, d = 확률분수(행, 합계, 기호, 무문맥, 무문맥합)
        if n * 최고d > 최고n * d or (n * 최고d == 최고n * d and 기호 < 최고):
            최고, 최고n, 최고d = 기호, n, d
    return 최고


def 직접지표(자료: dict[str, Any], 동결: dict[int, int], 뒤섞기: dict[int, int],
         정확행: dict[int, collections.Counter[int]], 정확합: collections.Counter[int],
         상태행: dict[int, collections.Counter[int]], 상태합: collections.Counter[int],
         무문맥: collections.Counter[int], 무문맥합: int) -> dict[str, Any]:
    C = 자료["triples"][4]
    전체 = sum(C.values())
    발동 = 0
    C문맥: set[int] = set()
    for 열쇠, 횟수 in C.items():
        앞, 현재, _ = 삼항풀기(열쇠)
        문맥 = 문맥열쇠(앞, 현재)
        if 문맥 in 동결:
            발동 += 횟수
            C문맥.add(문맥)
    상태문서: dict[int, set[str]] = collections.defaultdict(set)
    for 해시, 열 in 자료["c_docs"]:
        for 앞, 현재, _ in 삼항열(열):
            문맥 = 문맥열쇠(앞, 현재)
            if 문맥 in 동결:
                상태문서[동결[문맥]].add(해시)
    재등장 = sum(len(x) >= 2 for x in 상태문서.values())
    상태구성 = collections.Counter(동결.values())
    현재별상태: dict[int, set[int]] = collections.defaultdict(set)
    for 상태 in 상태구성:
        현재별상태[상태 >> 기호폭].add(상태)
    복제관측 = sum(len(x) >= 2 for x in 현재별상태.values())
    바닥후보 = [x for x, _ in 무문맥.most_common(64)]
    표본 = sorted(C문맥, key=lambda x: hashlib.sha256(f"344P:{x}".encode()).digest())[:4096]
    변화 = 0
    for 문맥 in 표본:
        기준 = 최상위(정확행.get(문맥), 정확합.get(문맥, 0), 무문맥, 무문맥합, 바닥후보)
        상태 = 동결[문맥]
        주력 = 최상위(상태행.get(상태), 상태합.get(상태, 0), 무문맥, 무문맥합, 바닥후보)
        변화 += int(기준 != 주력)
    return {
        "cloned_contexts": len(동결),
        "clone_states": len(상태구성),
        "observations_with_multiple_clones": 복제관측,
        "largest_clone_members": max(상태구성.values(), default=0),
        "c_activation_rate": 발동 / max(1, 전체),
        "clone_states_recur_two_or_more_c_docs": 재등장,
        "deranged_assignment_difference": sum(동결[x] != 뒤섞기[x] for x in 동결) / max(1, len(동결)),
        "rank_probe_contexts": len(표본),
        "rank_change_rate": 변화 / max(1, len(표본)),
    }


def 혼합손실(삼항: collections.Counter[int], 정확행: dict[int, collections.Counter[int]],
         정확합: collections.Counter[int], 대체행: dict[int, collections.Counter[int]],
         대체합: collections.Counter[int], 무문맥: collections.Counter[int], 무문맥합: int,
         사상: dict[int, int] | None, 현재행: dict[int, collections.Counter[int]] | None = None,
         현재합: collections.Counter[int] | None = None) -> tuple[int, int]:
    손실 = 0
    수 = 0
    for 열쇠, 횟수 in 삼항.items():
        앞, 현재, 다음글몸 = 삼항풀기(열쇠)
        문맥 = 문맥열쇠(앞, 현재)
        if 현재행 is not None and 현재합 is not None:
            행 = 현재행.get(현재)
            합 = 현재합.get(현재, 0)
        elif 사상 is not None and 문맥 in 사상:
            상태 = 사상[문맥]
            행 = 대체행.get(상태)
            합 = 대체합.get(상태, 0)
        else:
            행 = 정확행.get(문맥)
            합 = 정확합.get(문맥, 0)
        n, d = 확률분수(행, 합, 다음글몸, 무문맥, 무문맥합)
        손실 += 횟수 * 지원.부호손실Q16(n, d)
        수 += 횟수
    return 손실, 수


def 실행(args: argparse.Namespace, 연기: bool) -> dict[str, Any]:
    시작 = time.perf_counter()
    _, 글몸감사 = 지원.글몸전수감사()
    바이트한도 = args.smoke_bytes if 연기 else args.scan_bytes
    자료 = 자료읽기(Path(args.corpus), 바이트한도, args.max_seconds * 0.70)
    if min(자료["split_triples"]) < (100 if 연기 else 10_000):
        raise 예산미달(f"접기별 삼항 부족 {자료['split_triples']}")
    제안 = 복제제안(자료, args.min_support)
    동결, 반례 = 반례분리(자료, 제안)
    뒤섞기, 뒤차이, 뒤차이상한 = 복제뒤섞기(동결, 자료["contexts"][2])
    학습 = 자료["triples"][2]
    무문맥 = 자료["nexts"][2]
    무문맥합 = sum(무문맥.values())
    정확행, 정확합 = 삼항행표(학습)
    상태행, 상태합 = 삼항행표(학습, 동결)
    뒤행, 뒤합 = 삼항행표(학습, 뒤섞기)
    현재행, 현재합 = 지원.행표(자료["current_next"][2])
    직접 = 직접지표(자료, 동결, 뒤섞기, 정확행, 정확합, 상태행, 상태합, 무문맥, 무문맥합)
    직접["deranged_assignment_difference_constructor"] = 뒤차이
    직접["deranged_assignment_difference_ceiling"] = 뒤차이상한
    관문 = {
        "glim58_roundtrip_exact": 글몸감사["roundtrip_errors"] == 0 and 글몸감사["collisions"] == 0,
        "cloned_contexts_ge_256": 직접["cloned_contexts"] >= 256,
        "clone_states_ge_128": 직접["clone_states"] >= 128,
        "observations_with_multiple_clones_ge_32": 직접["observations_with_multiple_clones"] >= 32,
        "c_activation_ge_020": 직접["c_activation_rate"] >= 0.20,
        "recurrent_clone_states_ge_64": 직접["clone_states_recur_two_or_more_c_docs"] >= 64,
        "deranged_difference_ge_080": 직접["deranged_assignment_difference"] >= 0.80,
        "rank_change_ge_020": 직접["rank_change_rate"] >= 0.20,
        "document_hash_intersection_zero": 자료["doc_hash_intersections"] == 0,
    }
    결과: dict[str, Any] = {
        "code_version": 코드버전,
        "support_module_sha256": 파일해시(지원경로),
        "mode": "pipeline_smoke" if 연기 else "direct_scout",
        "corpus": str(Path(args.corpus).resolve()),
        "card_sha256": 파일해시(Path(args.card)),
        "read_bytes": 자료["read_bytes"],
        "lines": 자료["lines"],
        "split_docs": 자료["split_docs"],
        "split_triples": 자료["split_triples"],
        "frame_audit": 글몸감사,
        "proposal_contexts": len(제안),
        "delayed_counterexample": 반례,
        "direct_metrics": 직접,
        "direct_gates": 관문,
        "performance_suppressed": True,
    }
    if 연기:
        연기관문 = {
            "glim58_exact": 관문["glim58_roundtrip_exact"],
            "documents_disjoint": 관문["document_hash_intersection_zero"],
            "proposal_nonempty": len(제안) > 0,
            "frozen_nonempty": len(동결) > 0,
            "deranged_constructed": len(뒤섞기) == len(동결),
            "rank_probe_executed": 직접["rank_probe_contexts"] > 0,
        }
        결과["smoke_gates"] = 연기관문
        결과["verdict"] = "GLIM3_344P_PIPELINE_SMOKE_PASS" if all(연기관문.values()) else "GLIM3_344P_PIPELINE_SMOKE_FAIL"
    elif not all(관문.values()):
        결과["verdict"] = "GLIM3_344P_NO_SCORE"
    else:
        C = 자료["triples"][4]
        정확손실, 수 = 혼합손실(C, 정확행, 정확합, {}, collections.Counter(), 무문맥, 무문맥합, None)
        주력손실, _ = 혼합손실(C, 정확행, 정확합, 상태행, 상태합, 무문맥, 무문맥합, 동결)
        뒤손실, _ = 혼합손실(C, 정확행, 정확합, 뒤행, 뒤합, 무문맥, 무문맥합, 뒤섞기)
        현재손실, _ = 혼합손실(C, 정확행, 정확합, {}, collections.Counter(), 무문맥, 무문맥합, None, 현재행, 현재합)
        무문맥손실, _ = 혼합손실(C, {}, collections.Counter(), {}, collections.Counter(), 무문맥, 무문맥합, None)
        성능 = {
            "frames": 수,
            "exact_two_frame_bits_per_frame": 정확손실 / Q / 수,
            "main_bits_per_frame": 주력손실 / Q / 수,
            "deranged_bits_per_frame": 뒤손실 / Q / 수,
            "current_one_frame_bits_per_frame": 현재손실 / Q / 수,
            "contextless_bits_per_frame": 무문맥손실 / Q / 수,
            "main_relative_vs_deranged": 주력손실 / 뒤손실 - 1.0,
            "main_relative_vs_current_one_frame": 주력손실 / 현재손실 - 1.0,
            "main_relative_vs_exact_two_frame": 주력손실 / 정확손실 - 1.0,
        }
        성능관문 = {
            "main_beats_deranged_by_0005": 성능["main_relative_vs_deranged"] <= -0.005,
            "main_beats_current_by_0005": 성능["main_relative_vs_current_one_frame"] <= -0.005,
            "main_within_exact_plus_001": 성능["main_relative_vs_exact_two_frame"] <= 0.01,
        }
        결과.update({
            "performance_suppressed": False,
            "performance": 성능,
            "performance_gates": 성능관문,
            "verdict": "GLIM3_344P_CONTEXT_CLONE_PASS" if all(성능관문.values()) else "GLIM3_344P_CONTEXT_CLONE_FAIL",
            "official_completion_scores_before": {"learning": 58, "inference": 66, "output": 30},
        })
    결과["elapsed_seconds"] = time.perf_counter() - 시작
    이름 = "glim3_344p_smoke.json" if 연기 else "glim3_344p_context_clone_results.json"
    경로 = Path(args.output_dir) / 이름
    결과["result_sha256"] = 원자JSON쓰기(경로, 결과)
    진행("VERDICT", verdict=결과["verdict"], elapsed=f"{결과['elapsed_seconds']:.3f}", path=경로)
    return 결과


def 자기시험() -> dict[str, Any]:
    열쇠 = 삼항열쇠(1, 2, 3)
    if 삼항풀기(열쇠) != (1, 2, 3):
        raise 실험오류("삼항 실제자료형 왕복 실패")
    if 상태열쇠(2, 3) != 문맥열쇠(2, 3):
        raise 실험오류("상태주소 계약 실패")
    if 지원.부호손실Q16(1, 2) != Q:
        raise 실험오류("정수부호 1/2 exact 실패")
    return {"verdict": "GLIM3_344P_SELF_TEST_PASS", "tests": 3}


def 인수읽기() -> argparse.Namespace:
    파서 = argparse.ArgumentParser(description=__doc__)
    모드 = 파서.add_mutually_exclusive_group(required=True)
    모드.add_argument("--self-test", action="store_true")
    모드.add_argument("--pipeline-smoke", action="store_true")
    모드.add_argument("--direct-scout", action="store_true")
    파서.add_argument("--corpus", default=str(기본말뭉치))
    파서.add_argument("--card", default=str(기본카드))
    파서.add_argument("--output-dir", default=str(기본출력))
    파서.add_argument("--smoke-bytes", type=int, default=1_000_000)
    파서.add_argument("--scan-bytes", type=int, default=20_000_000)
    파서.add_argument("--min-support", type=int, default=4)
    파서.add_argument("--max-seconds", type=float, default=600.0)
    return 파서.parse_args()


def main() -> int:
    args = 인수읽기()
    try:
        if args.self_test:
            진행("SELF-TEST", **자기시험())
            return 0
        결과 = 실행(args, 연기=bool(args.pipeline_smoke))
        return 0 if 결과["verdict"].endswith("PASS") else 2
    except 예산미달 as 오류:
        진행("VERDICT", verdict="GLIM3_344P_BUDGET_LIMITED", reason=str(오류))
        return 3
    except Exception as 오류:
        진행("VERDICT", verdict="GLIM3_344P_INVALID", error_type=type(오류).__name__, reason=str(오류))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
