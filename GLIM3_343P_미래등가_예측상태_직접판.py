#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 343P — 미래등가 예측상태 자연문 직접판.

서로 다른 앞 GLIM58 글몸을 독립 미래 최빈값으로 합치고, 뒤 자료에서 누적
정수부호가 손해인 이력만 다시 가른다. 단어·공백·품사·역할 표지는 쓰지 않는다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import time
from array import array
from pathlib import Path
from typing import Any, Iterable

import glim_encoder

try:
    import resource
except ImportError:  # Windows 로컬 직접판
    resource = None


코드버전 = "GLIM3_343P_FUTURE_EQUIVALENT_PREDICTIVE_STATES_V1"
작업공간 = Path(__file__).resolve().parent
기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기본카드 = 작업공간 / "GLIM3_343P_미래등가_예측상태_직접판카드.md"
기본출력 = 작업공간 / "_glim3_343p_local"
한글시작 = 0xAC00
한글수 = 11_172
기호폭 = 14
기호마스크 = (1 << 기호폭) - 1
Q = 1 << 16


class 실험오류(RuntimeError):
    pass


class 예산미달(실험오류):
    pass


def 진행(표지: str, **값: Any) -> None:
    내용 = " ".join(f"{키}={값[키]}" for 키 in sorted(값))
    print(f"[{표지}] {내용}", flush=True)


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 파일:
        for 조각 in iter(lambda: 파일.read(1 << 20), b""):
            해시.update(조각)
    return 해시.hexdigest()


def 원자JSON쓰기(경로: Path, 내용: dict[str, Any]) -> str:
    경로.parent.mkdir(parents=True, exist_ok=True)
    원시 = (json.dumps(내용, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    임시 = 경로.with_suffix(경로.suffix + ".tmp")
    임시.write_bytes(원시)
    임시.replace(경로)
    return hashlib.sha256(원시).hexdigest()


def 정수로그2Q16(값: int) -> int:
    """양의 정수 log2를 곱셈·시프트만으로 Q16에 내린다."""
    if 값 <= 0:
        raise ValueError("log2 입력은 양수여야 한다")
    정수부 = 값.bit_length() - 1
    y = (값 << 16) >> 정수부
    소수부 = 0
    for 자리 in range(1, 17):
        y = (y * y) >> 16
        if y >= (2 << 16):
            y >>= 1
            소수부 |= 1 << (16 - 자리)
    return (정수부 << 16) | 소수부


def 부호손실Q16(분자: int, 분모: int) -> int:
    if not (0 < 분자 <= 분모):
        raise 실험오류(f"확률분수 오류: {분자}/{분모}")
    return 정수로그2Q16(분모) - 정수로그2Q16(분자)


def 글몸전수감사() -> tuple[tuple[int, ...], dict[str, Any]]:
    글몸들: list[int] = []
    복호오류 = 0
    길이오류 = 0
    for 번호 in range(한글수):
        글자 = chr(한글시작 + 번호)
        비트 = glim_encoder.encode_syllable(글자)
        길이오류 += int(len(비트) != 58)
        글몸 = int(비트, 2)
        글몸들.append(글몸)
        복호오류 += int(glim_encoder.decode_syllable(f"{글몸:058b}") != 글자)
    충돌 = len(글몸들) - len(set(글몸들))
    if 길이오류 or 복호오류 or 충돌:
        raise 실험오류(f"GLIM58 전수계약 실패 길이={길이오류} 복호={복호오류} 충돌={충돌}")
    return tuple(글몸들), {
        "syllables": 한글수,
        "bit_width": 58,
        "roundtrip_errors": 복호오류,
        "collisions": 충돌,
    }


def 한글번호열(문장: str) -> array:
    결과 = array("H")
    for 글자 in 문장:
        번호 = ord(글자) - 한글시작
        if 0 <= 번호 < 한글수:
            결과.append(번호)
    return 결과


def 문서접기(원시행: bytes) -> int:
    return hashlib.sha256(원시행.strip()).digest()[0] % 5


def 쌍열(열: array) -> Iterable[tuple[int, int]]:
    return zip(열, 열[1:])


def 쌍열쇠(앞: int, 뒤: int) -> int:
    return (앞 << 기호폭) | 뒤


def 쌍풀기(열쇠: int) -> tuple[int, int]:
    return 열쇠 >> 기호폭, 열쇠 & 기호마스크


def 자료읽기(경로: Path, 바이트한도: int, 시간한도: float) -> dict[str, Any]:
    시작 = time.perf_counter()
    쌍횟수 = [collections.Counter() for _ in range(5)]
    앞횟수 = [collections.Counter() for _ in range(5)]
    다음횟수 = [collections.Counter() for _ in range(5)]
    문서해시 = [set() for _ in range(5)]
    C문서: list[tuple[str, array]] = []
    읽은바이트 = 0
    행수 = 0
    with 경로.open("rb") as 파일:
        while 읽은바이트 < 바이트한도:
            원시행 = 파일.readline()
            if not 원시행:
                break
            읽은바이트 += len(원시행)
            행수 += 1
            if time.perf_counter() - 시작 > 시간한도:
                raise 예산미달("자료읽기 중 벽시계 한도 도달")
            정규 = 원시행.strip()
            if not 정규:
                continue
            접기 = 문서접기(정규)
            해시 = hashlib.sha256(정규).hexdigest()
            문서해시[접기].add(해시)
            열 = 한글번호열(정규.decode("utf-8", errors="ignore"))
            if len(열) < 2:
                continue
            if 접기 == 4:
                C문서.append((해시, 열))
            for 앞, 뒤 in 쌍열(열):
                쌍횟수[접기][쌍열쇠(앞, 뒤)] += 1
                앞횟수[접기][앞] += 1
                다음횟수[접기][뒤] += 1
    교집합 = 0
    for i in range(5):
        for j in range(i + 1, 5):
            교집합 += len(문서해시[i] & 문서해시[j])
    return {
        "pairs": 쌍횟수,
        "histories": 앞횟수,
        "nexts": 다음횟수,
        "doc_hashes": 문서해시,
        "c_docs": C문서,
        "read_bytes": 읽은바이트,
        "lines": 행수,
        "split_docs": [len(x) for x in 문서해시],
        "split_pairs": [sum(x.values()) for x in 쌍횟수],
        "doc_hash_intersections": 교집합,
        "elapsed_read": time.perf_counter() - 시작,
    }


def 최빈표(쌍횟수: collections.Counter[int]) -> dict[int, tuple[int, int]]:
    결과: dict[int, tuple[int, int]] = {}
    for 열쇠, 횟수 in 쌍횟수.items():
        앞, 뒤 = 쌍풀기(열쇠)
        현재 = 결과.get(앞)
        if 현재 is None or 횟수 > 현재[1] or (횟수 == 현재[1] and 뒤 < 현재[0]):
            결과[앞] = (뒤, 횟수)
    return 결과


def 상태제안(자료: dict[str, Any], 최소지지: int) -> dict[int, int]:
    최빈1 = 최빈표(자료["pairs"][0])
    최빈2 = 최빈표(자료["pairs"][1])
    제안: dict[int, int] = {}
    for 앞 in sorted(최빈1.keys() & 최빈2.keys()):
        if 자료["histories"][0][앞] < 최소지지 or 자료["histories"][1][앞] < 최소지지:
            continue
        if 최빈1[앞][0] == 최빈2[앞][0]:
            제안[앞] = 최빈1[앞][0]
    구성원 = collections.Counter(제안.values())
    return {앞: 상태 for 앞, 상태 in 제안.items() if 구성원[상태] >= 2}


def 행표(쌍횟수: collections.Counter[int], 사상: dict[int, int] | None = None) -> tuple[dict[int, collections.Counter[int]], collections.Counter[int]]:
    행들: dict[int, collections.Counter[int]] = {}
    합계 = collections.Counter()
    for 열쇠, 횟수 in 쌍횟수.items():
        앞, 뒤 = 쌍풀기(열쇠)
        행 = 사상.get(앞) if 사상 is not None else 앞
        if 행 is None:
            continue
        행들.setdefault(행, collections.Counter())[뒤] += 횟수
        합계[행] += 횟수
    return 행들, 합계


def 확률분수(행: collections.Counter[int] | None, 합계: int, 기호: int,
         무문맥: collections.Counter[int], 무문맥합: int) -> tuple[int, int]:
    바닥분자 = 2 * 무문맥.get(기호, 0) + 1
    바닥분모 = 2 * 무문맥합 + 한글수
    if 행 is None:
        return 바닥분자, 바닥분모
    return 행.get(기호, 0) * 바닥분모 + 바닥분자, (합계 + 1) * 바닥분모


def 표본손실(쌍횟수: collections.Counter[int], 행들: dict[int, collections.Counter[int]],
         행합: collections.Counter[int], 무문맥: collections.Counter[int], 무문맥합: int,
         사상: dict[int, int] | None = None) -> tuple[int, int]:
    손실 = 0
    개수 = 0
    for 열쇠, 횟수 in 쌍횟수.items():
        앞, 뒤 = 쌍풀기(열쇠)
        행키 = 사상.get(앞) if 사상 is not None else 앞
        if 행키 is None:
            행 = None
            합계 = 0
        else:
            행 = 행들.get(행키)
            합계 = 행합.get(행키, 0)
        분자, 분모 = 확률분수(행, 합계, 뒤, 무문맥, 무문맥합)
        손실 += 횟수 * 부호손실Q16(분자, 분모)
        개수 += 횟수
    return 손실, 개수


def 반례분리(자료: dict[str, Any], 제안: dict[int, int]) -> tuple[dict[int, int], dict[str, Any]]:
    B학습쌍 = 자료["pairs"][2]
    B반례쌍 = 자료["pairs"][3]
    무문맥 = 자료["nexts"][2]
    무문맥합 = sum(무문맥.values())
    개별행, 개별합 = 행표(B학습쌍)
    상태행, 상태합 = 행표(B학습쌍, 제안)
    반례행, 반례합 = 행표(B반례쌍)
    분리: set[int] = set()
    비교이력 = 0
    for 앞 in 제안:
        사건 = 반례행.get(앞)
        if 사건 is None or 반례합.get(앞, 0) < 4:
            continue
        비교이력 += 1
        개별손실 = 0
        상태손실 = 0
        for 뒤, 횟수 in 사건.items():
            n, d = 확률분수(개별행.get(앞), 개별합.get(앞, 0), 뒤, 무문맥, 무문맥합)
            개별손실 += 횟수 * 부호손실Q16(n, d)
            상태 = 제안[앞]
            n, d = 확률분수(상태행.get(상태), 상태합.get(상태, 0), 뒤, 무문맥, 무문맥합)
            상태손실 += 횟수 * 부호손실Q16(n, d)
        if 개별손실 + 58 * Q < 상태손실:
            분리.add(앞)
    동결 = {앞: 상태 for 앞, 상태 in 제안.items() if 앞 not in 분리}
    구성원 = collections.Counter(동결.values())
    동결 = {앞: 상태 for 앞, 상태 in 동결.items() if 구성원[상태] >= 2}
    return 동결, {
        "compared_histories": 비교이력,
        "split_histories": len(분리),
        "surviving_histories": len(동결),
        "surviving_states": len(set(동결.values())),
    }


def 지지도칸(값: int) -> int:
    return max(0, 값.bit_length() - 1)


def 상태뒤섞기(동결: dict[int, int], B지지: collections.Counter[int]) -> tuple[dict[int, int], float]:
    칸들: dict[int, list[int]] = collections.defaultdict(list)
    for 앞 in 동결:
        칸들[지지도칸(B지지.get(앞, 0))].append(앞)
    난수 = random.Random(343_000_019)
    결과 = dict(동결)
    바뀜 = 0
    for 앞들 in 칸들.values():
        앞들.sort()
        if len(앞들) < 2:
            continue
        표지들 = [동결[x] for x in 앞들]
        난수.shuffle(표지들)
        if len(set(표지들)) > 1 and any(표지들[i] == 동결[앞들[i]] for i in range(len(앞들))):
            표지들 = 표지들[1:] + 표지들[:1]
        for 앞, 표지 in zip(앞들, 표지들):
            결과[앞] = 표지
            바뀜 += int(표지 != 동결[앞])
    return 결과, 바뀜 / max(1, len(동결))


def 최상위(행: collections.Counter[int] | None, 합계: int,
        무문맥: collections.Counter[int], 무문맥합: int, 바닥후보: list[int]) -> int:
    후보 = set(바닥후보)
    if 행:
        후보.update(행)
    최고기호 = -1
    최고분자 = -1
    최고분모 = 1
    for 기호 in 후보:
        분자, 분모 = 확률분수(행, 합계, 기호, 무문맥, 무문맥합)
        if 분자 * 최고분모 > 최고분자 * 분모 or (
            분자 * 최고분모 == 최고분자 * 분모 and 기호 < 최고기호
        ):
            최고기호, 최고분자, 최고분모 = 기호, 분자, 분모
    return 최고기호


def 직접지표(자료: dict[str, Any], 동결: dict[int, int], 뒤섞기: dict[int, int],
         개별행: dict[int, collections.Counter[int]], 개별합: collections.Counter[int],
         상태행: dict[int, collections.Counter[int]], 상태합: collections.Counter[int],
         무문맥: collections.Counter[int], 무문맥합: int) -> dict[str, Any]:
    C쌍 = 자료["pairs"][4]
    전체 = sum(C쌍.values())
    발동 = sum(횟수 for 열쇠, 횟수 in C쌍.items() if 쌍풀기(열쇠)[0] in 동결)
    상태문서: dict[int, set[str]] = collections.defaultdict(set)
    for 해시, 열 in 자료["c_docs"]:
        for 앞, _ in 쌍열(열):
            if 앞 in 동결:
                상태문서[동결[앞]].add(해시)
    재등장 = sum(len(문서들) >= 2 for 문서들 in 상태문서.values())
    바닥후보 = [기호 for 기호, _ in 무문맥.most_common(64)]
    이력후보 = sorted(
        ({쌍풀기(k)[0] for k in C쌍 if 쌍풀기(k)[0] in 동결}),
        key=lambda x: hashlib.sha256(f"343P:{x}".encode()).digest(),
    )[:4096]
    순위변화 = 0
    for 앞 in 이력후보:
        기준 = 최상위(개별행.get(앞), 개별합.get(앞, 0), 무문맥, 무문맥합, 바닥후보)
        상태 = 동결[앞]
        주력 = 최상위(상태행.get(상태), 상태합.get(상태, 0), 무문맥, 무문맥합, 바닥후보)
        순위변화 += int(기준 != 주력)
    구성원 = collections.Counter(동결.values())
    return {
        "merged_histories": len(동결),
        "merged_states": len(구성원),
        "largest_state_members": max(구성원.values(), default=0),
        "c_activation_rate": 발동 / max(1, 전체),
        "states_recur_two_or_more_c_docs": 재등장,
        "deranged_assignment_difference": sum(동결[x] != 뒤섞기[x] for x in 동결) / max(1, len(동결)),
        "rank_probe_histories": len(이력후보),
        "rank_change_rate": 순위변화 / max(1, len(이력후보)),
    }


def 실행(args: argparse.Namespace, 연기: bool) -> dict[str, Any]:
    시작 = time.perf_counter()
    글몸들, 글몸감사 = 글몸전수감사()
    if any(글몸들[i] == 글몸들[j] for i, j in ((0, 1), (100, 101))):
        raise 실험오류("글몸 전수표 표본충돌")
    바이트한도 = args.smoke_bytes if 연기 else args.scan_bytes
    자료 = 자료읽기(Path(args.corpus), 바이트한도, args.max_seconds * 0.70)
    if min(자료["split_pairs"]) < (100 if 연기 else 10_000):
        raise 예산미달(f"접기별 쌍 표본 부족: {자료['split_pairs']}")
    제안 = 상태제안(자료, args.min_support)
    동결, 반례 = 반례분리(자료, 제안)
    뒤섞기, 뒤섞기변화 = 상태뒤섞기(동결, 자료["histories"][2])
    B학습쌍 = 자료["pairs"][2]
    무문맥 = 자료["nexts"][2]
    무문맥합 = sum(무문맥.values())
    개별행, 개별합 = 행표(B학습쌍)
    상태행, 상태합 = 행표(B학습쌍, 동결)
    뒤섞기행, 뒤섞기합 = 행표(B학습쌍, 뒤섞기)
    직접 = 직접지표(자료, 동결, 뒤섞기, 개별행, 개별합, 상태행, 상태합, 무문맥, 무문맥합)
    직접["deranged_assignment_difference_constructor"] = 뒤섞기변화
    관문 = {
        "glim58_roundtrip_exact": 글몸감사["roundtrip_errors"] == 0 and 글몸감사["collisions"] == 0,
        "merged_histories_ge_128": 직접["merged_histories"] >= 128,
        "merged_states_ge_32": 직접["merged_states"] >= 32,
        "c_activation_ge_020": 직접["c_activation_rate"] >= 0.20,
        "recurrent_states_ge_16": 직접["states_recur_two_or_more_c_docs"] >= 16,
        "deranged_difference_ge_080": 직접["deranged_assignment_difference"] >= 0.80,
        "rank_change_ge_020": 직접["rank_change_rate"] >= 0.20,
        "document_hash_intersection_zero": 자료["doc_hash_intersections"] == 0,
    }
    결과: dict[str, Any] = {
        "code_version": 코드버전,
        "mode": "pipeline_smoke" if 연기 else "direct_scout",
        "corpus": str(Path(args.corpus).resolve()),
        "corpus_sha256": 파일해시(Path(args.corpus)) if args.full_corpus_hash else "not_computed_direct_grade1",
        "card_sha256": 파일해시(Path(args.card)),
        "read_bytes": 자료["read_bytes"],
        "lines": 자료["lines"],
        "split_docs": 자료["split_docs"],
        "split_pairs": 자료["split_pairs"],
        "frame_audit": 글몸감사,
        "proposal_histories": len(제안),
        "delayed_counterexample": 반례,
        "direct_metrics": 직접,
        "direct_gates": 관문,
        "performance_suppressed": not all(관문.values()),
        "budget": {"byte_limit": 바이트한도, "wall_clock_seconds": args.max_seconds},
    }
    if 연기:
        연기관문 = {
            "glim58_roundtrip_exact": 관문["glim58_roundtrip_exact"],
            "document_hash_intersection_zero": 관문["document_hash_intersection_zero"],
            "proposal_nonempty": len(제안) > 0,
            "frozen_state_nonempty": len(동결) > 0,
            "deranged_state_constructed": len(뒤섞기) == len(동결),
            "rank_probe_executed": 직접["rank_probe_histories"] > 0,
        }
        결과["smoke_gates"] = 연기관문
        결과["performance_suppressed"] = True
        결과["verdict"] = (
            "GLIM3_343P_PIPELINE_SMOKE_PASS"
            if all(연기관문.values()) else "GLIM3_343P_PIPELINE_SMOKE_FAIL"
        )
    elif not all(관문.values()):
        결과["verdict"] = "GLIM3_343P_NO_SCORE"
    else:
        C쌍 = 자료["pairs"][4]
        기준손실, 수 = 표본손실(C쌍, 개별행, 개별합, 무문맥, 무문맥합)
        주력손실, _ = 표본손실(C쌍, 상태행, 상태합, 무문맥, 무문맥합, 동결)
        뒤손실, _ = 표본손실(C쌍, 뒤섞기행, 뒤섞기합, 무문맥, 무문맥합, 뒤섞기)
        무문맥손실, _ = 표본손실(C쌍, {}, collections.Counter(), 무문맥, 무문맥합)
        지표 = {
            "frames": 수,
            "individual_bits_per_frame": 기준손실 / Q / 수,
            "main_bits_per_frame": 주력손실 / Q / 수,
            "deranged_bits_per_frame": 뒤손실 / Q / 수,
            "contextless_bits_per_frame": 무문맥손실 / Q / 수,
            "main_relative_vs_deranged": 주력손실 / 뒤손실 - 1.0,
            "main_relative_vs_individual": 주력손실 / 기준손실 - 1.0,
            "main_relative_vs_contextless": 주력손실 / 무문맥손실 - 1.0,
        }
        성능관문 = {
            "main_beats_deranged_by_0005": 지표["main_relative_vs_deranged"] <= -0.005,
            "main_within_individual_plus_001": 지표["main_relative_vs_individual"] <= 0.01,
            "main_beats_contextless": 지표["main_relative_vs_contextless"] < 0.0,
        }
        결과.update({
            "performance_suppressed": False,
            "performance": 지표,
            "performance_gates": 성능관문,
            "verdict": "GLIM3_343P_FUTURE_EQUIVALENT_STATE_PASS" if all(성능관문.values()) else "GLIM3_343P_FUTURE_EQUIVALENT_STATE_FAIL",
            "official_completion_scores_before": {"learning": 58, "inference": 66, "output": 30},
        })
    결과["elapsed_seconds"] = time.perf_counter() - 시작
    try:
        if resource is None:
            raise RuntimeError("resource 모듈 없음")
        결과["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:
        결과["peak_rss_kib"] = None
    이름 = "glim3_343p_smoke.json" if 연기 else "glim3_343p_future_equivalent_state_results.json"
    경로 = Path(args.output_dir) / 이름
    결과["result_sha256"] = 원자JSON쓰기(경로, 결과)
    진행("VERDICT", verdict=결과["verdict"], elapsed=f"{결과['elapsed_seconds']:.3f}", path=경로)
    return 결과


def 자기시험() -> dict[str, Any]:
    검사 = 0
    for 값 in (1, 2, 3, 7, 255, 65_535, 1_000_003):
        로그 = 정수로그2Q16(값)
        if 값 & (값 - 1) == 0 and 로그 != (값.bit_length() - 1) * Q:
            raise 실험오류("정수로그 거듭제곱 exact 실패")
        검사 += 1
    손실 = 부호손실Q16(1, 2)
    if 손실 != Q:
        raise 실험오류("1/2 부호손실 exact 실패")
    검사 += 1
    작은 = {쌍열쇠(0, 1): 3, 쌍열쇠(0, 2): 1, 쌍열쇠(3, 1): 2}
    행, 합 = 행표(collections.Counter(작은))
    if 합[0] != 4 or 행[0][1] != 3 or 합[3] != 2:
        raise 실험오류("행표 실제자료형 실패")
    검사 += 1
    return {"verdict": "GLIM3_343P_SELF_TEST_PASS", "tests": 검사}


def 인수읽기() -> argparse.Namespace:
    파서 = argparse.ArgumentParser(description=__doc__)
    모드 = 파서.add_mutually_exclusive_group(required=True)
    모드.add_argument("--self-test", action="store_true")
    모드.add_argument("--pipeline-smoke", action="store_true")
    모드.add_argument("--direct-scout", action="store_true")
    파서.add_argument("--corpus", default=str(기본말뭉치))
    파서.add_argument("--card", default=str(기본카드))
    파서.add_argument("--output-dir", default=str(기본출력))
    파서.add_argument("--smoke-bytes", type=int, default=300_000)
    파서.add_argument("--scan-bytes", type=int, default=20_000_000)
    파서.add_argument("--min-support", type=int, default=4)
    파서.add_argument("--max-seconds", type=float, default=600.0)
    파서.add_argument("--full-corpus-hash", action="store_true")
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
        진행("VERDICT", verdict="GLIM3_343P_BUDGET_LIMITED", reason=str(오류))
        return 3
    except Exception as 오류:
        진행("VERDICT", verdict="GLIM3_343P_INVALID", error_type=type(오류).__name__, reason=str(오류))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
