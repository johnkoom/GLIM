#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 351P — 331Q 겹문맥 치환식을 exact 희소곱으로 실행한다.

새 의미식을 만들지 않는다. 331Q의 Python 문맥열 교집합과 완전히 같은 정수합을
희소행렬 곱으로 묶는다. 2MB 실제자료형 연기시험에서 느린 참조와 exact 동치를
확인한 뒤에만 20MB 직접판을 열며, 모든 직접관문이 통과하기 전에는 정답을 읽지
않는다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Iterable

import numpy as np
from scipy import sparse


코드버전 = "GLIM3_351P_EXACT_SPARSE_CONTEXT_SUBSTITUTION_V1"
카드경로 = Path("GLIM3_351P_겹문맥치환_exact희소가속_자연직접판카드.md")
출력폴더 = Path("_glim3_351p_local")
연기결과경로 = 출력폴더 / "glim3_351p_actual_type_smoke.json"
공식결과경로 = 출력폴더 / "glim3_351p_exact_sparse_context_substitution_results.json"
공식바이트 = 20_000_000
연기바이트 = 2_000_000
시간상한초 = 600.0
메모리상한 = 3 * 1024**3
문맥뒤섞기씨앗들 = (331_201, 331_202, 331_203)
좌우회전씨앗 = 351_301
붓스트랩횟수 = 5_000


def 진행(표지: str, **값: Any) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 모듈읽기(파일명: str, 이름: str):
    경로 = Path(__file__).with_name(파일명)
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    모듈 = importlib.util.module_from_spec(명세)
    assert 명세.loader is not None
    명세.loader.exec_module(모듈)
    return 모듈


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


def 현재메모리() -> int:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


def 고유양수선택(값들: Iterable[int]) -> int:
    값들 = [int(값) for 값 in 값들]
    최댓값 = max(값들)
    if 최댓값 <= 0:
        return -1
    선두 = [번호 for 번호, 값 in enumerate(값들) if 값 == 최댓값]
    return 선두[0] if len(선두) == 1 else -1


def 문맥열희소행렬(문맥열: dict[int, tuple[tuple[int, int], ...]], 폭: int):
    """가운데낱말별 exact 문맥열을 `문맥틀×낱말` 정수 CSR로 바꾼다."""
    틀들 = sorted({틀 for 열 in 문맥열.values() for 틀, _횟수 in 열})
    틀번호 = {틀: 번호 for 번호, 틀 in enumerate(틀들)}
    행: list[int] = []
    열: list[int] = []
    값: list[int] = []
    for 낱말 in sorted(문맥열):
        for 틀, 횟수 in 문맥열[낱말]:
            행.append(틀번호[int(틀)])
            열.append(int(낱말))
            값.append(int(횟수))
    행렬 = sparse.csr_matrix(
        (
            np.asarray(값, dtype=np.int64),
            (np.asarray(행, dtype=np.int32), np.asarray(열, dtype=np.int32)),
        ),
        shape=(len(틀들), 폭),
        dtype=np.int64,
    )
    행렬.sum_duplicates()
    행렬.sort_indices()
    return 행렬, 틀들


def 좌우결속회전(
    문맥열: dict[int, tuple[tuple[int, int], ...]], 폭: int, 씨앗: int
):
    """가운데·왼쪽·오른쪽 다중집합을 보존하고 좌우짝만 한 순환으로 끊는다."""
    발생수 = sum(횟수 for 열 in 문맥열.values() for _틀, 횟수 in 열)
    왼쪽 = np.empty(발생수, dtype=np.int32)
    가운데 = np.empty(발생수, dtype=np.int32)
    오른쪽 = np.empty(발생수, dtype=np.int32)
    위치 = 0
    for 낱말 in sorted(문맥열):
        for 틀, 횟수 in 문맥열[낱말]:
            끝 = 위치 + int(횟수)
            왼쪽[위치:끝] = int(틀) // 폭
            가운데[위치:끝] = int(낱말)
            오른쪽[위치:끝] = int(틀) % 폭
            위치 = 끝
    if 위치 != 발생수:
        raise AssertionError("좌우회전 발생수 불일치")

    순서 = np.arange(발생수, dtype=np.int64)
    난수 = np.random.default_rng(int(씨앗))
    난수.shuffle(순서)
    새오른쪽 = np.empty_like(오른쪽)
    새오른쪽[순서] = 오른쪽[np.roll(순서, -1)]

    새틀 = 왼쪽.astype(np.int64) * 폭 + 새오른쪽.astype(np.int64)
    결합열쇠 = 새틀 * 폭 + 가운데.astype(np.int64)
    고유열쇠, 횟수 = np.unique(결합열쇠, return_counts=True)
    고유틀 = 고유열쇠 // 폭
    고유가운데 = (고유열쇠 % 폭).astype(np.int32)
    틀목록, 행 = np.unique(고유틀, return_inverse=True)
    행렬 = sparse.csr_matrix(
        (
            횟수.astype(np.int64),
            (행.astype(np.int32), 고유가운데),
        ),
        shape=(len(틀목록), 폭),
        dtype=np.int64,
    )
    행렬.sum_duplicates()
    행렬.sort_indices()
    감사 = {
        "seed": int(씨앗),
        "occurrences": int(발생수),
        "original_edges": int(sum(len(열) for 열 in 문맥열.values())),
        "rotated_edges": int(행렬.nnz),
        "right_multiset_exact": bool(np.array_equal(np.sort(오른쪽), np.sort(새오른쪽))),
        "left_and_center_unchanged": True,
        "right_value_changed_rate": float(np.mean(오른쪽 != 새오른쪽)) if 발생수 else 0.0,
        "position_cycle_fixed_points": 0 if 발생수 > 1 else 발생수,
    }
    return 행렬, 감사


def 열재귀속행렬(F, 배선: dict[int, int], 폭: int):
    순열 = np.arange(폭, dtype=np.int32)
    for 목적, 원본 in 배선.items():
        순열[int(목적)] = int(원본)
    결과 = F[:, 순열].tocsr()
    결과.sort_indices()
    return 결과


def 점수행렬(C, F, 출발들: list[int], 후보들: list[int]):
    """`C[source,:] @ (F[:,candidate].T @ F).T` exact int64 계산."""
    시작 = time.perf_counter()
    후보부분 = F[:, np.asarray(후보들, dtype=np.int32)]
    치환 = (후보부분.T @ F).tocsr()
    점수 = (C[np.asarray(출발들, dtype=np.int32), :] @ 치환.T).toarray()
    if 점수.dtype != np.int64:
        점수 = 점수.astype(np.int64, copy=False)
    if np.any(점수 < 0):
        raise OverflowError("비음수 정수곱에서 음수 점수: int64 범위초과")
    감사 = {
        "F_shape": [int(x) for x in F.shape],
        "F_edges": int(F.nnz),
        "substitution_edges": int(치환.nnz),
        "score_shape": [int(x) for x in 점수.shape],
        "score_nonzero_rate": float(np.mean(점수 != 0)) if 점수.size else 0.0,
        "score_max": int(점수.max()) if 점수.size else 0,
        "elapsed_seconds": time.perf_counter() - 시작,
    }
    return 점수, 감사


def 느린점수(C, 문맥열, 출발: int, 후보: int, 모듈331, 배선=None) -> int:
    시작, 끝 = int(C.indptr[출발]), int(C.indptr[출발 + 1])
    합 = 0
    후보원본 = int(배선.get(후보, 후보)) if 배선 is not None else int(후보)
    후보열 = 문맥열.get(후보원본, ())
    for 대여자, 연결값 in zip(C.indices[시작:끝], C.data[시작:끝]):
        대여자 = int(대여자)
        대여원본 = int(배선.get(대여자, 대여자)) if 배선 is not None else 대여자
        겹침, _항, _비교 = 모듈331.열교집합(문맥열.get(대여원본, ()), 후보열)
        합 += int(연결값) * int(겹침)
    return 합


def 문항색인(무표지묶음):
    납작 = []
    for 후보씨앗, 문항들 in 무표지묶음:
        for 행번호, 문항 in enumerate(문항들):
            납작.append({"candidate_seed": int(후보씨앗), "row": 행번호, **문항})
    출발들 = sorted({int(행["source"]) for 행 in 납작})
    후보들 = sorted({int(후보) for 행 in 납작 for 후보 in 행["candidates"]})
    return 납작, 출발들, 후보들, {값: i for i, 값 in enumerate(출발들)}, {
        값: i for i, 값 in enumerate(후보들)
    }


def 기준CCTC(그래프, 납작, 모듈323):
    선택들 = []
    점수열 = []
    for 행 in 납작:
        후보들 = [int(x) for x in 행["candidates"]]
        상태 = 모듈323.공유상태(그래프, int(행["source"]))
        점수 = [int(x) for x in 모듈323.전체점수(그래프, 상태, 후보들)]
        선택들.append(고유양수선택(점수))
        점수열.append(점수)
    return 선택들, 점수열


def 방향선택(점수, 납작, 출발번호, 후보번호):
    결과 = []
    for 행 in 납작:
        s = 출발번호[int(행["source"])]
        값들 = [int(점수[s, 후보번호[int(t)]]) for t in 행["candidates"]]
        결과.append(고유양수선택(값들))
    return 결과


def 합의선택(앞선택, 뒤선택, 기준선택):
    최종 = []
    발동 = []
    for 앞, 뒤, 기준 in zip(앞선택, 뒤선택, 기준선택):
        켬 = 앞 >= 0 and 앞 == 뒤
        발동.append(켬)
        최종.append(앞 if 켬 else 기준)
    return 최종, 발동


def 차이율(앞, 뒤, 마스크=None) -> float:
    번호들 = range(len(앞)) if 마스크 is None else [i for i, 켬 in enumerate(마스크) if 켬]
    번호들 = list(번호들)
    return 100.0 * sum(앞[i] != 뒤[i] for i in 번호들) / len(번호들) if 번호들 else 0.0


def 쓰인문맥낱말(C, 문맥열, 출발들, 후보들):
    결과 = {int(x) for x in 후보들 if int(x) in 문맥열}
    for 출발 in 출발들:
        시작, 끝 = int(C.indptr[출발]), int(C.indptr[출발 + 1])
        결과.update(int(x) for x in C.indices[시작:끝] if int(x) in 문맥열)
    return 결과


def 이동률(배선, 낱말들) -> float:
    if not 낱말들:
        return 0.0
    return 100.0 * sum(int(배선.get(w, w)) != int(w) for w in 낱말들) / len(낱말들)


def 실마리하한(
    납작, 발동, 앞선택, 뒤선택, C앞, C뒤, F앞열, F뒤열, 모듈331, 상한=128
):
    """문턱을 증명하는 데 필요한 128개의 고유 exact 실마리까지만 센다."""
    실마리 = set()
    for 행번호, (행, 켬) in enumerate(zip(납작, 발동)):
        if not 켬:
            continue
        for 방향, 선택, C, F열 in (
            ("AtoB", 앞선택[행번호], C앞, F뒤열),
            ("BtoA", 뒤선택[행번호], C뒤, F앞열),
        ):
            if 선택 < 0:
                continue
            출발 = int(행["source"])
            목표 = int(행["candidates"][선택])
            목표열 = F열.get(목표, ())
            시작, 끝 = int(C.indptr[출발]), int(C.indptr[출발 + 1])
            for 대여자 in C.indices[시작:끝]:
                대여자 = int(대여자)
                앞 = 뒤 = 0
                대여열 = F열.get(대여자, ())
                while 앞 < len(대여열) and 뒤 < len(목표열):
                    f1 = int(대여열[앞][0])
                    f2 = int(목표열[뒤][0])
                    if f1 < f2:
                        앞 += 1
                    elif f1 > f2:
                        뒤 += 1
                    else:
                        실마리.add((방향, 출발, 대여자, f1, 목표))
                        if len(실마리) >= 상한:
                            return len(실마리), True
                        앞 += 1
                        뒤 += 1
    return len(실마리), False


def 붓스트랩차이(앞, 뒤, 기본문항수: int, 씨앗: int):
    """세 후보씨앗이 공유하는 300개 기본문항을 한 묶음으로 재표집한다."""
    난수 = random.Random(int(씨앗))
    씨앗수 = len(앞) // 기본문항수
    값들 = []
    for _ in range(붓스트랩횟수):
        뽑기 = [난수.randrange(기본문항수) for _ in range(기본문항수)]
        차이 = 0
        for 씨앗번호 in range(씨앗수):
            시작 = 씨앗번호 * 기본문항수
            차이 += sum(앞[시작 + i] - 뒤[시작 + i] for i in 뽑기)
        값들.append(100.0 * 차이 / (기본문항수 * 씨앗수))
    값들.sort()
    return [값들[int(0.025 * len(값들))], 값들[int(0.975 * len(값들))]]


def 정확도(선택들, 정답들, 마스크=None):
    번호들 = range(len(선택들)) if 마스크 is None else [i for i, 켬 in enumerate(마스크) if 켬]
    번호들 = list(번호들)
    맞음 = [int(선택들[i] == 정답들[i]) for i in 번호들]
    return (100.0 * sum(맞음) / len(맞음) if 맞음 else 0.0), 맞음


def 자료와문항(모듈323, 모듈325, 모듈331):
    낱말들, 주소들, 그래프, 자산 = 모듈323.저장자산읽기(모듈323.로컬322)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    빈도20, 시험행, 직접쌍, 훑기20 = 모듈323.자료한번훑기(
        모듈323.로컬말뭉치, 모듈325.입력바이트, 모듈325.기존바이트, 낱말번호
    )
    구간후보, 순위 = 모듈325.기본문항후보(
        모듈323, 시험행, 낱말들, 낱말번호, 빈도20, 그래프, 직접쌍
    )
    기본문항 = 모듈325.기본문항고정(구간후보)
    if len(기본문항) != 300:
        raise RuntimeError(f"기본문항 {len(기본문항)} != 300")
    무표지, 봉투SHA, 봉투행 = 모듈331.무표지문항과봉투(
        기본문항, 모듈325.후보씨앗들, 모듈325.후보수
    )
    return {
        "words": 낱말들,
        "addresses": 주소들,
        "graph": 그래프,
        "assets": 자산,
        "word_id": 낱말번호,
        "frequency20": 빈도20,
        "direct_pairs": 직접쌍,
        "scan20": 훑기20,
        "rank": 순위,
        "base_queries": 기본문항,
        "unlabeled": 무표지,
        "envelope_sha256": 봉투SHA,
        "envelope_rows": 봉투행,
    }


def 실행(연기: bool):
    전체시작 = time.perf_counter()
    모듈323 = 모듈읽기("GLIM3_323A_TOP32_INDEPENDENT_PROMOTION_COLAB.py", "g323_351")
    모듈325 = 모듈읽기("GLIM3_325P_LEAK_FREE_NATURAL_UNSEEN_PLATE.py", "g325_351")
    모듈331 = 모듈읽기("GLIM3_331Q_ADIOS_CONTEXT_SUBSTITUTION_COST_SCOUT.py", "g331_351")
    고정 = 자료와문항(모듈323, 모듈325, 모듈331)
    낱말들 = 고정["words"]
    폭 = len(낱말들)
    납작, 출발들, 후보들, 출발번호, 후보번호 = 문항색인(고정["unlabeled"])

    바이트 = 연기바이트 if 연기 else 공식바이트
    빈도, 쌍횟수, 원시문맥열, 훑기 = 모듈331.접두자료읽기(
        모듈323.로컬말뭉치, 바이트, 고정["word_id"], 모듈323
    )
    C = (
        모듈331.양의PPMI_CSR(쌍횟수[0], 폭),
        모듈331.양의PPMI_CSR(쌍횟수[1], 폭),
    )
    F열 = (모듈331.문맥열고정(원시문맥열[0]), 모듈331.문맥열고정(원시문맥열[1]))
    F0, _틀0 = 문맥열희소행렬(F열[0], 폭)
    F1, _틀1 = 문맥열희소행렬(F열[1], 폭)
    좌우F0, 좌우감사0 = 좌우결속회전(F열[0], 폭, 좌우회전씨앗 * 2)
    좌우F1, 좌우감사1 = 좌우결속회전(F열[1], 폭, 좌우회전씨앗 * 2 + 1)
    del 원시문맥열

    기준선택, 기준점수 = 기준CCTC(고정["graph"], 납작, 모듈323)
    앞점수, 앞감사 = 점수행렬(C[0], F1, 출발들, 후보들)
    뒤점수, 뒤감사 = 점수행렬(C[1], F0, 출발들, 후보들)
    앞선택 = 방향선택(앞점수, 납작, 출발번호, 후보번호)
    뒤선택 = 방향선택(뒤점수, 납작, 출발번호, 후보번호)
    주력선택, 주력발동 = 합의선택(앞선택, 뒤선택, 기준선택)

    사용A = 쓰인문맥낱말(C[1], F열[0], 출발들, 후보들)
    사용B = 쓰인문맥낱말(C[0], F열[1], 출발들, 후보들)
    대조들 = []
    첫배선 = None
    첫빠른대조점수 = None
    for 씨앗 in 문맥뒤섞기씨앗들:
        배선A, 감사A = 모듈331.Sattolo문맥열배선(F열[0], 빈도, C[0], 씨앗 * 2)
        배선B, 감사B = 모듈331.Sattolo문맥열배선(F열[1], 빈도, C[1], 씨앗 * 2 + 1)
        if 첫배선 is None:
            첫배선 = (배선A, 배선B)
        감사A["used_context_word_movement_percent"] = 이동률(배선A, 사용A)
        감사B["used_context_word_movement_percent"] = 이동률(배선B, 사용B)
        pF0 = 열재귀속행렬(F0, 배선A, 폭)
        pF1 = 열재귀속행렬(F1, 배선B, 폭)
        p앞점수, _ = 점수행렬(C[0], pF1, 출발들, 후보들)
        p뒤점수, _ = 점수행렬(C[1], pF0, 출발들, 후보들)
        if 첫빠른대조점수 is None:
            첫빠른대조점수 = (p앞점수, p뒤점수)
        p앞선택 = 방향선택(p앞점수, 납작, 출발번호, 후보번호)
        p뒤선택 = 방향선택(p뒤점수, 납작, 출발번호, 후보번호)
        p최종, p발동 = 합의선택(p앞선택, p뒤선택, 기준선택)
        대조들.append({
            "name": f"문맥귀속뒤섞기{씨앗}",
            "seed": int(씨앗),
            "A_audit": 감사A,
            "B_audit": 감사B,
            "forward_choices": p앞선택,
            "backward_choices": p뒤선택,
            "final_choices": p최종,
            "activation": p발동,
        })

    lr앞점수, _ = 점수행렬(C[0], 좌우F1, 출발들, 후보들)
    lr뒤점수, _ = 점수행렬(C[1], 좌우F0, 출발들, 후보들)
    lr앞선택 = 방향선택(lr앞점수, 납작, 출발번호, 후보번호)
    lr뒤선택 = 방향선택(lr뒤점수, 납작, 출발번호, 후보번호)
    lr최종, lr발동 = 합의선택(lr앞선택, lr뒤선택, 기준선택)
    대조들.append({
        "name": "좌우결속회전",
        "seed": 좌우회전씨앗,
        "A_audit": 좌우감사0,
        "B_audit": 좌우감사1,
        "forward_choices": lr앞선택,
        "backward_choices": lr뒤선택,
        "final_choices": lr최종,
        "activation": lr발동,
    })

    # 실제자료형 exact 등가: 비영 점수를 우선하고 원본·첫 뒤섞기를 느린 식과 대조한다.
    검사쌍 = []
    for i, 행 in enumerate(납작):
        for 후보 in 행["candidates"]:
            s = 출발번호[int(행["source"])]
            t = 후보번호[int(후보)]
            크기 = max(int(앞점수[s, t]), int(뒤점수[s, t]))
            검사쌍.append((크기, i, int(후보)))
    검사쌍.sort(reverse=True)
    선택검사 = 검사쌍[:64]
    동치오류 = 0
    비영참조 = 0
    검사기록 = []
    assert 첫배선 is not None
    assert 첫빠른대조점수 is not None
    for _크기, i, 후보 in 선택검사:
        행 = 납작[i]
        출발 = int(행["source"])
        s = 출발번호[출발]
        t = 후보번호[후보]
        빠른AB = int(앞점수[s, t])
        빠른BA = int(뒤점수[s, t])
        느린AB = 느린점수(C[0], F열[1], 출발, 후보, 모듈331)
        느린BA = 느린점수(C[1], F열[0], 출발, 후보, 모듈331)
        느린pAB = 느린점수(C[0], F열[1], 출발, 후보, 모듈331, 첫배선[1])
        느린pBA = 느린점수(C[1], F열[0], 출발, 후보, 모듈331, 첫배선[0])
        빠른pAB = int(첫빠른대조점수[0][s, t])
        빠른pBA = int(첫빠른대조점수[1][s, t])
        값들 = (빠른AB, 느린AB, 빠른BA, 느린BA, 빠른pAB, 느린pAB,
                빠른pBA, 느린pBA)
        동치오류 += int(값들[0] != 값들[1] or 값들[2] != 값들[3] or
                         값들[4] != 값들[5] or 값들[6] != 값들[7])
        비영참조 += int(any(값들))
        if len(검사기록) < 8:
            검사기록.append({"row": i, "candidate": 후보, "values": list(값들)})

    실마리수, 실마리문턱 = 실마리하한(
        납작, 주력발동, 앞선택, 뒤선택, C[0], C[1], F열[0], F열[1], 모듈331
    )

    씨앗별직접 = []
    for 씨앗번호, 후보씨앗 in enumerate(모듈325.후보씨앗들):
        시작 = 씨앗번호 * 300
        끝 = 시작 + 300
        부분 = slice(시작, 끝)
        행 = {
            "candidate_seed": int(후보씨앗),
            "consensus_activation_percent": 100.0 * sum(주력발동[부분]) / 300,
            "choice_difference_vs_cctc_percent": 차이율(주력선택[부분], 기준선택[부분]),
            "choice_difference_vs_controls_percent": [
                차이율(주력선택[부분], 대조["final_choices"][부분]) for 대조 in 대조들
            ],
        }
        씨앗별직접.append(행)

    주소오류 = sum(모듈323.주소복원(주소) != 낱말 for 주소, 낱말 in zip(고정["addresses"], 낱말들))
    주소충돌 = len(고정["addresses"]) - len(set(고정["addresses"]))
    후보중복 = sum(len(행["candidates"]) != len(set(행["candidates"])) for 행 in 납작)
    직접누출 = sum(
        int(행["source"]) * 폭 + int(후보) in 고정["direct_pairs"]
        for 행 in 납작 for 후보 in 행["candidates"]
    )
    비발동회귀 = sum(
        주력선택[i] != 기준선택[i] for i, 켬 in enumerate(주력발동) if not 켬
    )
    문맥이동최솟값 = min(
        min(대조["A_audit"]["used_context_word_movement_percent"],
            대조["B_audit"]["used_context_word_movement_percent"])
        for 대조 in 대조들 if 대조["name"].startswith("문맥귀속")
    )

    직접관문 = {
        "integrity_zero": 주소오류 == 0 and 주소충돌 == 0 and 후보중복 == 0
        and 직접누출 == 0 and 훑기["document_overlap_A_B"] == 0,
        "exact_equivalence": 동치오류 == 0 and len(선택검사) >= 32,
        "activation_each_seed_ge_20": all(x["consensus_activation_percent"] >= 20.0 for x in 씨앗별직접),
        "difference_vs_cctc_each_seed_ge_20": all(
            x["choice_difference_vs_cctc_percent"] >= 20.0 for x in 씨앗별직접
        ),
        "difference_vs_every_control_each_seed_ge_20": all(
            min(x["choice_difference_vs_controls_percent"]) >= 20.0 for x in 씨앗별직접
        ),
        "context_derangement_movement_ge_95": 문맥이동최솟값 >= 95.0,
        "unique_cross_half_clues_ge_128": 실마리문턱,
        "inactive_cctc_regression_zero": 비발동회귀 == 0,
    }
    연기통과 = 직접관문["integrity_zero"] and 직접관문["exact_equivalence"]
    지금경과 = time.perf_counter() - 전체시작
    자원관문 = 지금경과 <= 시간상한초 and 현재메모리() <= 메모리상한
    직접전체통과 = all(직접관문.values()) and 자원관문

    결과 = {
        "code_version": 코드버전,
        "smoke": bool(연기),
        "source": {
            "code_sha256": 파일해시(Path(__file__)),
            "card_sha256": 파일해시(카드경로),
            "corpus": str(모듈323.로컬말뭉치),
            "vocabulary_sha256": 고정["assets"].get("vocabulary_sha256"),
        },
        "configuration": {
            "bytes": 바이트,
            "queries_per_seed": 300,
            "candidate_seeds": list(모듈325.후보씨앗들),
            "context_derangement_seeds": list(문맥뒤섞기씨앗들),
            "backprop_used": False,
            "external_pretrained_used": False,
        },
        "scan": 훑기,
        "matrices": {
            "C_edges_A_B": [int(C[0].nnz), int(C[1].nnz)],
            "F_edges_A_B": [int(F0.nnz), int(F1.nnz)],
            "forward": 앞감사,
            "backward": 뒤감사,
        },
        "integrity": {
            "address_roundtrip_mismatches": 주소오류,
            "address_collisions": 주소충돌,
            "candidate_duplicates": 후보중복,
            "direct_source_candidate_leaks": 직접누출,
            "document_overlap_A_B": 훑기["document_overlap_A_B"],
            "sealed_answer_sha256": 고정["envelope_sha256"],
            "sealed_answer_rows": 고정["envelope_rows"],
        },
        "equivalence": {
            "checked_scores": len(선택검사) * 4,
            "nonzero_reference_rows": 비영참조,
            "mismatches": 동치오류,
            "examples": 검사기록,
        },
        "direct": {
            "per_seed": 씨앗별직접,
            "main_activation_percent": 100.0 * sum(주력발동) / len(주력발동),
            "cross_half_unique_clue_lower_bound": 실마리수,
            "cross_half_clue_threshold_reached": 실마리문턱,
            "context_derangement_min_used_movement_percent": 문맥이동최솟값,
            "inactive_cctc_regressions": 비발동회귀,
            "controls": [
                {열쇠: 값 for 열쇠, 값 in 대조.items()
                 if 열쇠 not in {"forward_choices", "backward_choices", "final_choices", "activation"}}
                for 대조 in 대조들
            ],
            "gates": 직접관문,
            "resource_gate": 자원관문,
        },
        "performance": None,
        "answer_reads_after_direct_gate": 0,
        "rss_bytes_before_performance": 현재메모리(),
    }

    if 연기:
        결과["verdict"] = (
            "GLIM3_351P_ACTUAL_TYPE_SMOKE_PASS" if 연기통과 and 자원관문
            else "GLIM3_351P_ACTUAL_TYPE_SMOKE_INVALID"
        )
    elif not 직접전체통과:
        결과["verdict"] = "GLIM3_351P_NO_SCORE_DIRECT"
    else:
        # 여기서 처음 정답을 재구성한다. 후보열과 봉투 SHA가 무표지판과 같아야 한다.
        라벨문항 = []
        정답들 = []
        for 씨앗 in 모듈325.후보씨앗들:
            문항들 = 모듈325.후보판만들기(고정["base_queries"], 씨앗)
            라벨문항.extend(문항들)
            정답들.extend(int(행["answer"]) for 행 in 문항들)
        _무표지2, 봉투2, _행수2 = 모듈331.무표지문항과봉투(
            고정["base_queries"], 모듈325.후보씨앗들, 모듈325.후보수
        )
        if 봉투2 != 고정["envelope_sha256"]:
            raise RuntimeError("성능개봉 봉투 SHA 불일치")
        if any(
            int(라벨문항[i]["source"]) != int(납작[i]["source"])
            or [int(x) for x in 라벨문항[i]["candidates"]] != [int(x) for x in 납작[i]["candidates"]]
            for i in range(len(납작))
        ):
            raise RuntimeError("성능개봉 문항 계약 불일치")

        주력정확, 주력맞음 = 정확도(주력선택, 정답들)
        기준정확, 기준맞음 = 정확도(기준선택, 정답들)
        대조성능 = []
        for 대조 in 대조들:
            값, 맞음 = 정확도(대조["final_choices"], 정답들)
            앞값, 앞맞음 = 정확도(대조["forward_choices"], 정답들)
            뒤값, 뒤맞음 = 정확도(대조["backward_choices"], 정답들)
            대조성능.append({"name": 대조["name"], "accuracy": 값, "hits": 맞음,
                         "forward_accuracy": 앞값, "forward_hits": 앞맞음,
                         "backward_accuracy": 뒤값, "backward_hits": 뒤맞음})
        앞정확, 앞맞음 = 정확도(앞선택, 정답들)
        뒤정확, 뒤맞음 = 정확도(뒤선택, 정답들)
        후보전용씨앗 = []
        후보최강맞음 = []
        씨앗성능 = []
        for 씨앗번호, 씨앗 in enumerate(모듈325.후보씨앗들):
            시작, 끝 = 씨앗번호 * 300, (씨앗번호 + 1) * 300
            후보평가 = 모듈325.후보전용평가(라벨문항[시작:끝], 낱말들, 고정["rank"])
            최강후보 = max(후보평가["accuracy_percent"], key=후보평가["accuracy_percent"].get)
            후보최강맞음.extend(후보평가["hits"][최강후보])
            최강대조 = max(대조성능, key=lambda x: sum(x["hits"][시작:끝]))
            후보전용씨앗.append({
                "candidate_seed": int(씨앗),
                "strongest": 최강후보,
                "accuracy": 후보평가["accuracy_percent"][최강후보],
            })
            주 = 100.0 * sum(주력맞음[시작:끝]) / 300
            기 = 100.0 * sum(기준맞음[시작:끝]) / 300
            대 = 100.0 * sum(최강대조["hits"][시작:끝]) / 300
            후 = 후보평가["accuracy_percent"][최강후보]
            씨앗성능.append({
                "candidate_seed": int(씨앗), "main": 주, "cctc": 기,
                "strongest_context_control": 최강대조["name"],
                "context_control": 대, "candidate_only": 후,
                "main_minus_cctc": 주 - 기, "main_minus_context_control": 주 - 대,
                "main_minus_candidate_only": 주 - 후,
            })
        최강대조전체 = max(대조성능, key=lambda x: x["accuracy"])
        주력대기준구간 = 붓스트랩차이(주력맞음, 기준맞음, 300, 351_401)
        주력대대조구간 = 붓스트랩차이(주력맞음, 최강대조전체["hits"], 300, 351_402)
        주력대후보구간 = 붓스트랩차이(주력맞음, 후보최강맞음, 300, 351_403)
        앞최강대조 = max(대조성능, key=lambda x: x["forward_accuracy"])
        뒤최강대조 = max(대조성능, key=lambda x: x["backward_accuracy"])
        앞구간 = 붓스트랩차이(앞맞음, 앞최강대조["forward_hits"], 300, 351_404)
        뒤구간 = 붓스트랩차이(뒤맞음, 뒤최강대조["backward_hits"], 300, 351_405)
        발동주력정확, 발동주력맞음 = 정확도(주력선택, 정답들, 주력발동)
        발동기준정확, _발동기준맞음 = 정확도(기준선택, 정답들, 주력발동)
        성능관문 = {
            "each_seed_main_minus_cctc_ge_3": all(x["main_minus_cctc"] >= 3.0 for x in 씨앗성능),
            "main_vs_cctc_bootstrap_low_gt_0": 주력대기준구간[0] > 0,
            "each_seed_main_minus_context_ge_10": all(
                x["main_minus_context_control"] >= 10.0 for x in 씨앗성능
            ),
            "each_seed_main_minus_candidate_ge_20": all(
                x["main_minus_candidate_only"] >= 20.0 for x in 씨앗성능
            ),
            "main_vs_context_bootstrap_low_gt_0": 주력대대조구간[0] > 0,
            "main_vs_candidate_bootstrap_low_gt_0": 주력대후보구간[0] > 0,
            "activated_main_minus_cctc_ge_10": 발동주력정확 - 발동기준정확 >= 10.0,
            "forward_minus_control_ge_3_and_low_gt_0": (
                앞정확 - 앞최강대조["forward_accuracy"] >= 3.0 and 앞구간[0] > 0
            ),
            "backward_minus_control_ge_3_and_low_gt_0": (
                뒤정확 - 뒤최강대조["backward_accuracy"] >= 3.0 and 뒤구간[0] > 0
            ),
            "inactive_cctc_regression_zero": 비발동회귀 == 0,
        }
        결과["performance"] = {
            "queries": len(정답들),
            "main_accuracy": 주력정확,
            "cctc_accuracy": 기준정확,
            "per_seed": 씨앗성능,
            "context_controls": [
                {k: v for k, v in x.items() if k not in {"hits", "forward_hits", "backward_hits"}}
                for x in 대조성능
            ],
            "strongest_context_control": 최강대조전체["name"],
            "candidate_only": 후보전용씨앗,
            "main_vs_cctc_ci95": 주력대기준구간,
            "main_vs_context_ci95": 주력대대조구간,
            "main_vs_candidate_ci95": 주력대후보구간,
            "activated_main_accuracy": 발동주력정확,
            "activated_cctc_accuracy": 발동기준정확,
            "forward_accuracy": 앞정확,
            "forward_strongest_control": 앞최강대조["name"],
            "forward_vs_control_ci95": 앞구간,
            "backward_accuracy": 뒤정확,
            "backward_strongest_control": 뒤최강대조["name"],
            "backward_vs_control_ci95": 뒤구간,
            "gates": 성능관문,
        }
        결과["answer_reads_after_direct_gate"] = len(정답들)
        결과["verdict"] = (
            "GLIM3_351P_EXACT_CONTEXT_SUBSTITUTION_PASS"
            if all(성능관문.values()) else "GLIM3_351P_EXACT_CONTEXT_SUBSTITUTION_FAIL"
        )

    결과["elapsed_seconds"] = time.perf_counter() - 전체시작
    결과["rss_bytes"] = 현재메모리()
    결과["stop_reason"] = "completed" if 결과["elapsed_seconds"] <= 시간상한초 else "budget-limited"
    결과["claim_boundary"] = (
        "20MB 개발 자연판의 exact 좌우문맥 치환 증거이며 독립승격·BPC·자유생성·"
        "packed-XNOR 실행 증거가 아니다."
    )
    경로 = 연기결과경로 if 연기 else 공식결과경로
    원자JSON(결과, 경로)
    진행("VERDICT", verdict=결과["verdict"], elapsed=round(결과["elapsed_seconds"], 3), path=경로)
    return 결과


def main() -> None:
    파서 = argparse.ArgumentParser()
    파서.add_argument("--smoke", action="store_true")
    인수 = 파서.parse_args()
    결과 = 실행(bool(인수.smoke))
    if 결과["verdict"].endswith("INVALID"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
