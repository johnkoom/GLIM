#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 331Q — 겹문맥 치환잇셈의 1% 실제형 비용정찰.

이 파일은 성능실험기가 아니다. 325P의 자연 미본 문항 300개×후보씨앗 3개를
정답 없는 실제 list 자료형으로 재구성한 뒤, 말뭉치 최대 200,000바이트에서만
331Q의 정확 F/C 자료형과 문맥열 재귀속 비용을 잰다. 정답은 되돌릴 수 없는
SHA-256 한 줄로만 봉인하며 정확도·정답 위치·후보 선택 성능은 열지 않는다.

비용정찰의 판정 범위:
  * 실제 한국어 GLIM 낱말주소, 문서 SHA A/B, 희소 CSR, list/tuple 실행계약
  * 50k/100k/200k의 F 관계선·문맥틀·필요 교집합·정수곱·RSS·벽시계
  * 가중 문맥열 Sattolo 3팔의 실행비용과 이동률 성장추세
  * 실제 작업량에서 20MB로 보수 외삽한 600초 코드제작 자격

200k 이동률 95%는 여기서 성패문턱으로 쓰지 않는다. 문맥프로필은 자료량과 함께
자라므로 추세만 기록하고, 95%는 향후 실제 20MB 직접판 관문으로 남긴다.
"""

from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from scipy import sparse


코드버전 = "GLIM3_331Q_ADIOS_CONTEXT_SUBSTITUTION_COST_SCOUT_V1"
원리최대바이트 = 200_000
확인지점들 = (50_000, 100_000, 200_000)
직접판바이트 = 20_000_000
시간상한초 = 600.0
문맥뒤섞기씨앗들 = (331_201, 331_202, 331_203)
출력폴더 = Path("_glim3_331q_cost_scout")
결과경로 = 출력폴더 / "glim3_331q_adios_context_substitution_cost_scout_results.json"
정답봉투경로 = 출력폴더 / "glim3_331q_answer_envelope.sha256"


def 진행(표지: str, **값) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 모듈읽기(파일명: str, 이름: str):
    경로 = Path(__file__).with_name(파일명)
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    모듈 = importlib.util.module_from_spec(명세)
    assert 명세.loader is not None
    명세.loader.exec_module(모듈)
    return 모듈


def 현재메모리() -> int:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


def q8_log2_ratio(분자: int, 분모: int) -> int:
    """322A의 정수 Q8 양의 PPMI 식을 그대로 옮긴다."""
    if 분자 <= 분모 or 분모 <= 0:
        return 0
    값 = (분자 << 31) // 분모
    지수 = 값.bit_length() - 32
    값 >>= 지수
    소수 = 0
    for 번호 in range(8):
        값 = (값 * 값) >> 31
        if 값 >= (1 << 32):
            값 >>= 1
            소수 |= 1 << (7 - 번호)
    return 지수 * 256 + 소수


def 절반번호(문서해시: bytes) -> int:
    """시험접기와 겹치지 않는 문서 SHA 뒤쪽 8바이트로 A/B를 고정한다."""
    return int.from_bytes(문서해시[8:16], "big") & 1


def 무표지문항과봉투(기본문항, 후보씨앗들, 후보수: int):
    """정답은 SHA 누산기에만 넣고 실행 문항에는 source/candidates만 남긴다."""
    봉투 = hashlib.sha256()
    무표지묶음 = []
    봉인기록수 = 0
    for 후보씨앗 in 후보씨앗들:
        난수 = random.Random(int(후보씨앗))
        문항들 = []
        for 행번호, 행 in enumerate(기본문항):
            정답낱말 = int(행["target"])
            후보들 = [정답낱말, *난수.sample(행["pool"], 후보수 - 1)]
            난수.shuffle(후보들)
            정답자리 = 후보들.index(정답낱말)
            봉인행 = {
                "candidate_seed": int(후보씨앗),
                "row": 행번호,
                "group": 행["group"],
                "source": int(행["source"]),
                "candidates": [int(x) for x in 후보들],
                "target": 정답낱말,
                "answer": int(정답자리),
            }
            봉투.update(
                json.dumps(
                    봉인행, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            )
            봉투.update(b"\n")
            봉인기록수 += 1
            del 봉인행, 정답자리, 정답낱말
            문항들.append({
                "group": 행["group"],
                "segment": 행["segment"],
                "source": int(행["source"]),
                "candidates": [int(x) for x in 후보들],
            })
        무표지묶음.append((int(후보씨앗), 문항들))
    return 무표지묶음, 봉투.hexdigest(), 봉인기록수


def 접두자료읽기(path: Path, 최대바이트: int, 낱말번호, 모듈323):
    """완전한 행만 읽어 문서중복 제거·시험 제외·A/B 분리를 한 번에 수행한다."""
    폭 = len(낱말번호)
    빈도 = collections.Counter()
    쌍횟수 = (collections.Counter(), collections.Counter())
    # 가운데 낱말 -> (왼쪽,오른쪽) 문맥틀 -> exact 횟수
    문맥열 = (collections.defaultdict(collections.Counter),
              collections.defaultdict(collections.Counter))
    본문해시들 = set()
    절반문서 = (set(), set())
    읽은바이트 = 원시행 = 중복 = 시험문서 = 훈련문서 = 0
    훈련절반 = [0, 0]
    접두해시 = hashlib.sha256()

    with path.open("rb") as 손잡이:
        while 읽은바이트 < 최대바이트:
            원문 = 손잡이.readline()
            if not 원문:
                break
            if 읽은바이트 + len(원문) > 최대바이트:
                break
            읽은바이트 += len(원문)
            원시행 += 1
            접두해시.update(원문)
            낱말열 = 모듈323.한글낱말들(원문)
            if 낱말열 is None:
                continue
            문서해시 = 모듈323.정규해시(낱말열)
            if 문서해시 in 본문해시들:
                중복 += 1
                continue
            본문해시들.add(문서해시)
            if 모듈323.시험접기(문서해시):
                시험문서 += 1
                continue
            절반 = 절반번호(문서해시)
            절반문서[절반].add(문서해시)
            훈련문서 += 1
            훈련절반[절반] += 1
            번호열 = [낱말번호.get(낱말, -1) for 낱말 in 낱말열]
            빈도.update(번호 for 번호 in 번호열 if 번호 >= 0)
            for 출발, 도착 in zip(번호열, 번호열[1:]):
                if 출발 >= 0 and 도착 >= 0:
                    쌍횟수[절반][출발 * 폭 + 도착] += 1
            for 위치 in range(1, len(번호열) - 1):
                왼쪽, 가운데, 오른쪽 = 번호열[위치 - 1: 위치 + 2]
                if 왼쪽 >= 0 and 가운데 >= 0 and 오른쪽 >= 0:
                    문맥틀 = 왼쪽 * 폭 + 오른쪽
                    문맥열[절반][가운데][문맥틀] += 1

    감사 = {
        "requested_bytes": 최대바이트,
        "bytes_read_complete_lines": 읽은바이트,
        "prefix_sha256": 접두해시.hexdigest(),
        "raw_lines": 원시행,
        "duplicates_removed": 중복,
        "test_documents_excluded": 시험문서,
        "train_documents": 훈련문서,
        "train_documents_A_B": 훈련절반,
        "document_overlap_A_B": len(절반문서[0] & 절반문서[1]),
        "unique_documents": len(본문해시들),
    }
    return 빈도, 쌍횟수, 문맥열, 감사


def 양의PPMI_CSR(쌍횟수, 폭: int):
    행합 = np.zeros(폭, dtype=np.int64)
    열합 = np.zeros(폭, dtype=np.int64)
    전체 = 0
    for 열쇠, 횟수 in 쌍횟수.items():
        출발, 도착 = divmod(int(열쇠), 폭)
        행합[출발] += int(횟수)
        열합[도착] += int(횟수)
        전체 += int(횟수)

    행 = []
    열 = []
    값 = []
    for 열쇠, 횟수 in 쌍횟수.items():
        출발, 도착 = divmod(int(열쇠), 폭)
        분자 = int(횟수) * int(전체)
        분모 = int(행합[출발]) * int(열합[도착])
        q8 = q8_log2_ratio(분자, 분모)
        if q8 > 0:
            행.append(출발)
            열.append(도착)
            값.append(q8)
    행렬 = sparse.csr_matrix(
        (np.asarray(값, dtype=np.int64),
         (np.asarray(행, dtype=np.int32), np.asarray(열, dtype=np.int32))),
        shape=(폭, 폭), dtype=np.int64,
    )
    행렬.sum_duplicates()
    행렬.sort_indices()
    return 행렬


def 문맥열고정(문맥열):
    """실행 중 사전 변형을 막기 위해 각 열을 정렬 tuple로 고정한다."""
    return {
        int(낱말): tuple(sorted((int(틀), int(횟수)) for 틀, 횟수 in 열.items()))
        for 낱말, 열 in 문맥열.items() if 열
    }


def 열교집합(앞열, 뒤열):
    앞 = 뒤 = 0
    합 = 공통항 = 비교 = 0
    while 앞 < len(앞열) and 뒤 < len(뒤열):
        비교 += 1
        앞틀, 앞횟수 = 앞열[앞]
        뒤틀, 뒤횟수 = 뒤열[뒤]
        if 앞틀 < 뒤틀:
            앞 += 1
        elif 앞틀 > 뒤틀:
            뒤 += 1
        else:
            합 += int(앞횟수) * int(뒤횟수)
            공통항 += 1
            앞 += 1
            뒤 += 1
    return 합, 공통항, 비교


def 방향비용(C, F열, 무표지묶음, 배선=None):
    """S_H 식의 실제 정수 작업을 수행하되 선택·정답·정확도는 만들지 않는다."""
    시작 = time.perf_counter()
    교집합캐시 = {}
    필요교집합 = 공통문맥항 = 문맥열쇠비교 = F곱 = C곱 = 대여사용 = 0
    요청낱말 = set()
    문맥보유요청 = set()
    생산낱말 = set()
    누산검사 = 0

    def 실제열(낱말: int):
        원본 = int(배선.get(낱말, 낱말)) if 배선 is not None else 낱말
        return F열.get(원본, ())

    for _씨앗, 문항들 in 무표지묶음:
        for 문항 in 문항들:
            출발 = int(문항["source"])
            시작칸, 끝칸 = int(C.indptr[출발]), int(C.indptr[출발 + 1])
            대여자들 = C.indices[시작칸:끝칸]
            연결값들 = C.data[시작칸:끝칸]
            for 후보 in tuple(int(x) for x in 문항["candidates"]):
                후보열 = 실제열(후보)
                요청낱말.add(후보)
                if 후보열:
                    문맥보유요청.add(후보)
                후보누산 = 0
                for 대여자, 연결값 in zip(대여자들, 연결값들):
                    대여자 = int(대여자)
                    대여사용 += 1
                    요청낱말.add(대여자)
                    대여열 = 실제열(대여자)
                    if 대여열:
                        문맥보유요청.add(대여자)
                    열쇠 = (대여자, 후보)
                    if 열쇠 not in 교집합캐시:
                        E, 항수, 비교수 = 열교집합(대여열, 후보열)
                        교집합캐시[열쇠] = E
                        필요교집합 += 1
                        공통문맥항 += 항수
                        문맥열쇠비교 += 비교수
                        F곱 += 항수
                    E = 교집합캐시[열쇠]
                    if E > 0:
                        후보누산 += int(연결값) * int(E)
                        C곱 += 1
                        생산낱말.add(대여자)
                        생산낱말.add(후보)
                누산검사 ^= 후보누산 & ((1 << 63) - 1)
    경과 = time.perf_counter() - 시작
    # 누산검사는 실행 누락 방지용일 뿐 결과 점수나 후보 선택이 아니다.
    if 누산검사 < 0:
        raise AssertionError("도달 불가")
    return {
        "elapsed_seconds": 경과,
        "required_unique_ut_intersections": 필요교집합,
        "donor_candidate_uses": 대여사용,
        "shared_context_terms": 공통문맥항,
        "context_key_comparisons": 문맥열쇠비교,
        "integer_multiplies_F": F곱,
        "integer_multiplies_C": C곱,
        "integer_multiplies_total": F곱 + C곱,
        "requested_words": 요청낱말,
        "requested_words_with_context": 문맥보유요청,
        "productive_words": 생산낱말,
        "answer_reads": 0,
        "accuracy_evaluations": 0,
        "candidate_choice_evaluations": 0,
    }


def Sattolo문맥열배선(F열, 빈도, C, 씨앗: int):
    """고정 카드의 정확 칸 안에서 완성된 가중 문맥열 전체를 한 주기로 옮긴다."""
    csc = C.tocsc()
    출력차수 = np.diff(C.indptr)
    입력차수 = np.diff(csc.indptr)
    묶음 = collections.defaultdict(list)
    for 낱말, 열 in F열.items():
        고유문맥 = len(열)
        전체문맥 = sum(횟수 for _틀, 횟수 in 열)
        빈도칸 = int(빈도.get(낱말, 0)).bit_length()
        출력차수칸 = int(출력차수[낱말]).bit_length()
        입력차수칸 = int(입력차수[낱말]).bit_length()
        묶음[(고유문맥, 전체문맥, 빈도칸, 출력차수칸, 입력차수칸)].append(int(낱말))

    난수 = random.Random(int(씨앗))
    배선 = {낱말: 낱말 for 낱말 in F열}
    이동가능 = set()
    단독 = 0
    for 열쇠 in sorted(묶음):
        구성원 = sorted(묶음[열쇠])
        if len(구성원) < 2:
            단독 += len(구성원)
            continue
        난수.shuffle(구성원)
        for 위치, 낱말 in enumerate(구성원):
            배선[낱말] = 구성원[(위치 + 1) % len(구성원)]
            이동가능.add(낱말)

    이동가능고정점 = sum(배선[낱말] == 낱말 for 낱말 in 이동가능)
    일대일 = len(set(배선.values())) == len(배선)
    정확통계보존 = all(
        len(F열[낱말]) == len(F열[배선[낱말]])
        and sum(v for _f, v in F열[낱말]) == sum(v for _f, v in F열[배선[낱말]])
        for 낱말 in F열
    )
    return 배선, {
        "seed": int(씨앗),
        "active_context_columns": len(F열),
        "bins": len(묶음),
        "movable_columns": len(이동가능),
        "singleton_columns": 단독,
        "movable_fixed_points": 이동가능고정점,
        "one_to_one": 일대일,
        "exact_unique_and_total_preserved_per_destination": 정확통계보존,
    }


def 이동률(배선, 낱말집합) -> float:
    if not 낱말집합:
        return 0.0
    이동 = sum(int(배선.get(낱말, 낱말)) != 낱말 for 낱말 in 낱말집합)
    return 100.0 * 이동 / len(낱말집합)


def 공개비용(행):
    """set과 내부 누산을 제거해 JSON에 비용계수만 남긴다."""
    return {
        열쇠: 값 for 열쇠, 값 in 행.items()
        if 열쇠 not in {"requested_words", "requested_words_with_context", "productive_words"}
    } | {
        "requested_word_count": len(행["requested_words"]),
        "requested_words_with_context_count": len(행["requested_words_with_context"]),
        "productive_word_count": len(행["productive_words"]),
    }


def 지점정찰(요청바이트, path, 낱말번호, 모듈323, 무표지묶음):
    시작 = time.perf_counter()
    빈도, 쌍횟수, 원시문맥열, 훑기 = 접두자료읽기(
        path, 요청바이트, 낱말번호, 모듈323
    )
    폭 = len(낱말번호)
    C = (양의PPMI_CSR(쌍횟수[0], 폭), 양의PPMI_CSR(쌍횟수[1], 폭))
    F = (문맥열고정(원시문맥열[0]), 문맥열고정(원시문맥열[1]))
    del 원시문맥열

    원본AB = 방향비용(C[0], F[1], 무표지묶음)
    원본BA = 방향비용(C[1], F[0], 무표지묶음)
    뒤섞기결과 = []
    for 씨앗 in 문맥뒤섞기씨앗들:
        배선A, 감사A = Sattolo문맥열배선(F[0], 빈도, C[0], 씨앗 * 2)
        배선B, 감사B = Sattolo문맥열배선(F[1], 빈도, C[1], 씨앗 * 2 + 1)
        비용AB = 방향비용(C[0], F[1], 무표지묶음, 배선B)
        비용BA = 방향비용(C[1], F[0], 무표지묶음, 배선A)
        감사A["requested_context_word_movement_percent"] = 이동률(
            배선A, 원본BA["requested_words_with_context"]
        )
        감사B["requested_context_word_movement_percent"] = 이동률(
            배선B, 원본AB["requested_words_with_context"]
        )
        감사A["productive_word_movement_percent"] = 이동률(
            배선A, 원본BA["productive_words"]
        )
        감사B["productive_word_movement_percent"] = 이동률(
            배선B, 원본AB["productive_words"]
        )
        뒤섞기결과.append({
            "seed": int(씨앗),
            "A_column_assignment": 감사A,
            "B_column_assignment": 감사B,
            "A_to_B_cost": 공개비용(비용AB),
            "B_to_A_cost": 공개비용(비용BA),
            "elapsed_seconds": 비용AB["elapsed_seconds"] + 비용BA["elapsed_seconds"],
        })

    문맥틀집합 = [set(), set()]
    F관계선 = []
    F발생 = []
    for 절반 in (0, 1):
        F관계선.append(sum(len(열) for 열 in F[절반].values()))
        F발생.append(sum(횟수 for 열 in F[절반].values() for _틀, 횟수 in 열))
        for 열 in F[절반].values():
            문맥틀집합[절반].update(틀 for 틀, _횟수 in 열)

    경과 = time.perf_counter() - 시작
    결과 = {
        "requested_bytes": 요청바이트,
        "scan": 훑기,
        "F": {
            "edges_A_B": F관계선,
            "occurrences_A_B": F발생,
            "unique_templates_A_B": [len(x) for x in 문맥틀집합],
            "unique_templates_union": len(문맥틀집합[0] | 문맥틀집합[1]),
            "active_word_columns_A_B": [len(F[0]), len(F[1])],
        },
        "C": {
            "positive_edges_A_B": [int(C[0].nnz), int(C[1].nnz)],
            "types": [type(C[0]).__name__, type(C[1]).__name__],
        },
        "original_cost": {
            "A_to_B": 공개비용(원본AB),
            "B_to_A": 공개비용(원본BA),
        },
        "derangement_arms": 뒤섞기결과,
        "total_integer_multiplies_all_four_arms": (
            원본AB["integer_multiplies_total"] + 원본BA["integer_multiplies_total"]
            + sum(
                팔["A_to_B_cost"]["integer_multiplies_total"]
                + 팔["B_to_A_cost"]["integer_multiplies_total"]
                for 팔 in 뒤섞기결과
            )
        ),
        "rss_bytes": 현재메모리(),
        "elapsed_seconds": 경과,
        "answer_reads": 0,
        "accuracy_evaluations": 0,
    }
    return 결과


def 증가차수(값들):
    """배수 2 지점에서 관측한 성장차수. 1~2 사이로 보수 제한한다."""
    양수 = [max(float(값), 1e-9) for 값 in 값들]
    차수들 = []
    for 앞, 뒤 in zip(양수, 양수[1:]):
        차수들.append(math.log(max(뒤 / 앞, 1.0), 2.0))
    return min(2.0, max(1.0, *차수들))


def 외삽(지점들, 고정초: float):
    경과들 = [행["elapsed_seconds"] for 행 in 지점들]
    작업량들 = [
        행["total_integer_multiplies_all_four_arms"]
        + sum(
            행["original_cost"][방향]["required_unique_ut_intersections"]
            + 행["original_cost"][방향]["context_key_comparisons"]
            for 방향 in ("A_to_B", "B_to_A")
        )
        for 행 in 지점들
    ]
    실제바이트 = max(1, int(지점들[-1]["scan"]["bytes_read_complete_lines"]))
    배수 = 직접판바이트 / 실제바이트
    시간차수 = 증가차수(경과들)
    작업차수 = 증가차수(작업량들)
    적용차수 = max(시간차수, 작업차수)
    # 측정잡음·파이썬 객체비용을 위해 2배 안전계수를 둔다.
    원리상한 = 2.0 * 경과들[-1] * (배수 ** 적용차수)
    전체상한 = 고정초 + 원리상한
    return {
        "fixed_plate_and_asset_seconds": 고정초,
        "principle_prefix_seconds": 경과들,
        "work_units": 작업량들,
        "runtime_growth_order": 시간차수,
        "work_growth_order": 작업차수,
        "applied_growth_order": 적용차수,
        "byte_scale_ratio": 배수,
        "safety_factor": 2.0,
        "predicted_20MB_upper_seconds": 전체상한,
        "budget_seconds": 시간상한초,
        "within_budget": 전체상한 <= 시간상한초,
        "formula": "fixed + 2 * t_200k * (20MB/actual_200k)^max(runtime_order,work_order)",
    }


def 이동률전망(지점들):
    """95%는 판정하지 않고 log2 자료량 기울기로 20MB 가능성만 진단한다."""
    계열 = []
    for 행 in 지점들:
        값들 = []
        for 팔 in 행["derangement_arms"]:
            값들.append(팔["A_column_assignment"]["requested_context_word_movement_percent"])
            값들.append(팔["B_column_assignment"]["requested_context_word_movement_percent"])
        계열.append(sum(값들) / len(값들) if 값들 else 0.0)
    if len(계열) >= 2:
        마지막기울기 = 계열[-1] - 계열[-2]
        남은두배 = math.log2(직접판바이트 / 확인지점들[-1])
        예측 = min(100.0, max(0.0, 계열[-1] + 마지막기울기 * 남은두배))
    else:
        마지막기울기 = 0.0
        예측 = 계열[-1] if 계열 else 0.0
    return {
        "mean_requested_context_word_movement_percent_by_prefix": 계열,
        "last_doubling_slope_percentage_points": 마지막기울기,
        "diagnostic_20MB_projection_percent": 예측,
        "future_20MB_gate_percent": 95.0,
        "used_for_current_verdict": False,
        "warning": "작은 접두 자료의 문맥프로필이 아직 자라는 중이므로 전망은 진단값일 뿐이다.",
    }


def 실행():
    전체시작 = time.perf_counter()
    모듈323 = 모듈읽기(
        "GLIM3_323A_TOP32_INDEPENDENT_PROMOTION_COLAB.py", "glim3_323_for_331q"
    )
    모듈325 = 모듈읽기(
        "GLIM3_325P_LEAK_FREE_NATURAL_UNSEEN_PLATE.py", "glim3_325_for_331q"
    )

    고정시작 = time.perf_counter()
    낱말들, 주소들, 그래프, 자산 = 모듈323.저장자산읽기(모듈323.로컬322)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    빈도20M, 시험행, 직접쌍, 훑기20M = 모듈323.자료한번훑기(
        모듈323.로컬말뭉치, 모듈325.입력바이트, 모듈325.기존바이트, 낱말번호
    )
    구간후보, _순위 = 모듈325.기본문항후보(
        모듈323, 시험행, 낱말들, 낱말번호, 빈도20M, 그래프, 직접쌍
    )
    기본문항 = 모듈325.기본문항고정(구간후보)
    if len(기본문항) != 2 * 모듈325.문항수_구간별:
        raise RuntimeError(f"325P 기본문항 부족: {len(기본문항)}")
    무표지묶음, 정답SHA, 봉인기록수 = 무표지문항과봉투(
        기본문항, 모듈325.후보씨앗들, 모듈325.후보수
    )

    출력폴더.mkdir(parents=True, exist_ok=True)
    정답봉투경로.write_text(정답SHA + "\n", encoding="ascii")
    del 기본문항, 구간후보, 빈도20M, 시험행

    주소오류 = sum(모듈323.주소복원(주소) != 낱말 for 주소, 낱말 in zip(주소들, 낱말들))
    주소충돌 = len(주소들) - len(set(주소들))
    주소자료형오류 = sum(not isinstance(주소, bytes) for 주소 in 주소들)
    무표지필드 = sum(
        int("answer" in 문항 or "target" in 문항)
        for _씨앗, 문항들 in 무표지묶음 for 문항 in 문항들
    )
    후보중복 = sum(
        len(문항["candidates"]) != len(set(문항["candidates"]))
        for _씨앗, 문항들 in 무표지묶음 for 문항 in 문항들
    )
    직접누출 = sum(
        int(문항["source"]) * len(낱말들) + int(후보) in 직접쌍
        for _씨앗, 문항들 in 무표지묶음 for 문항 in 문항들
        for 후보 in 문항["candidates"]
    )
    실제형감사 = {
        "address_roundtrip_mismatches": 주소오류,
        "address_collisions": 주소충돌,
        "address_non_bytes": 주소자료형오류,
        "unlabeled_query_answer_or_target_fields": 무표지필드,
        "candidate_duplicates": 후보중복,
        "direct_source_candidate_leaks": 직접누출,
        "query_container_type": type(무표지묶음[0][1]).__name__,
        "candidate_container_type": type(무표지묶음[0][1][0]["candidates"]).__name__,
        "asset_C_container_type": type(그래프["csr"]).__name__,
        "candidate_seeds": [int(x[0]) for x in 무표지묶음],
        "queries_per_seed": [len(x[1]) for x in 무표지묶음],
        "sealed_answer_records": 봉인기록수,
        "sealed_answer_sha256": 정답SHA,
        "sealed_answer_envelope_path": str(정답봉투경로),
        "answer_position_reads_after_seal": 0,
        "accuracy_evaluations": 0,
        "score_opened": False,
    }
    계약통과 = (
        주소오류 == 0 and 주소충돌 == 0 and 주소자료형오류 == 0
        and 무표지필드 == 0 and 후보중복 == 0 and 직접누출 == 0
        and 실제형감사["query_container_type"] == "list"
        and 실제형감사["candidate_container_type"] == "list"
        and sparse.isspmatrix_csr(그래프["csr"])
    )
    고정경과 = time.perf_counter() - 고정시작

    지점들 = []
    for 바이트 in 확인지점들:
        행 = 지점정찰(바이트, 모듈323.로컬말뭉치, 낱말번호, 모듈323, 무표지묶음)
        지점들.append(행)
        진행(
            "SCOUT",
            bytes=행["scan"]["bytes_read_complete_lines"],
            F=sum(행["F"]["edges_A_B"]),
            C=sum(행["C"]["positive_edges_A_B"]),
            multiplies=행["total_integer_multiplies_all_four_arms"],
            elapsed=round(행["elapsed_seconds"], 3),
        )

    외삽결과 = 외삽(지점들, 고정경과)
    이동전망 = 이동률전망(지점들)
    문서계약 = all(행["scan"]["document_overlap_A_B"] == 0 for 행 in 지점들)
    대조계약 = all(
        팔[절반]["movable_fixed_points"] == 0
        and 팔[절반]["one_to_one"]
        and 팔[절반]["exact_unique_and_total_preserved_per_destination"]
        for 행 in 지점들 for 팔 in 행["derangement_arms"]
        for 절반 in ("A_column_assignment", "B_column_assignment")
    )
    실제형전체통과 = 계약통과 and 문서계약 and 대조계약

    if not 실제형전체통과:
        판정 = "GLIM3_331Q_COST_SCOUT_INVALID_CONTRACT"
        코드제작자격 = False
    elif not 외삽결과["within_budget"]:
        판정 = "GLIM3_331Q_COST_SCOUT_FAIL_PREDICTED_BUDGET"
        코드제작자격 = False
    else:
        판정 = "GLIM3_331Q_COST_SCOUT_PASS_CODE_PRODUCTION_ELIGIBLE"
        코드제작자격 = True

    결과 = {
        "code_version": 코드버전,
        "verdict": 판정,
        "code_production_eligible": 코드제작자격,
        "configuration": {
            "principle_max_bytes": 원리최대바이트,
            "principle_fraction_of_20MB": 원리최대바이트 / 직접판바이트,
            "checkpoints": list(확인지점들),
            "future_direct_bytes": 직접판바이트,
            "future_runtime_budget_seconds": 시간상한초,
            "backprop_used": False,
            "float_learning_used": False,
            "performance_opened": False,
        },
        "assets": 자산,
        "plate_20MB_scan": 훑기20M,
        "real_type_and_label_isolation_audit": 실제형감사,
        "fixed_plate_and_asset_elapsed_seconds": 고정경과,
        "prefix_results": 지점들,
        "runtime_extrapolation": 외삽결과,
        "derangement_growth_diagnostic": 이동전망,
        "contract": {
            "real_types_and_unlabeled_pass": 계약통과,
            "document_sha_A_B_overlap_zero": 문서계약,
            "derangement_exactness_pass": 대조계약,
            "movement_95_percent_used_as_current_gate": False,
            "movement_95_percent_retained_for_future_20MB_direct_gate": True,
        },
        "answer_reads_after_seal": 0,
        "accuracy_evaluations": 0,
        "candidate_choice_evaluations": 0,
        "performance_score": None,
        "rss_bytes": 현재메모리(),
        "elapsed_seconds": time.perf_counter() - 전체시작,
        "claim_boundary": [
            "331Q의 1% 실제형 비용과 자료형 계약만 판정했다.",
            "정답 위치·정확도·후보 선택 성능은 열지 않았다.",
            "200k 이동률은 성장 진단이며 95% 관문은 향후 20MB 직접판에 남는다.",
            "BPC·자유생성·101 환류·packed-XNOR 실행을 증명하지 않는다.",
        ],
    }
    결과경로.write_text(json.dumps(결과, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    진행(
        "VERDICT",
        verdict=판정,
        predicted_upper=round(외삽결과["predicted_20MB_upper_seconds"], 3),
        movement_projection=round(이동전망["diagnostic_20MB_projection_percent"], 3),
        elapsed=round(결과["elapsed_seconds"], 3),
    )
    진행("RESULTS", path=결과경로)
    return 결과


if __name__ == "__main__":
    실행()
