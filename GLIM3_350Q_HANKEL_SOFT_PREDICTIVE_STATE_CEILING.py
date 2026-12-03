#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 350Q: 과거2-미래2 행켈표의 연성 예측상태 정보상한."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds
from scipy.stats import rankdata

from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio


코드버전 = "GLIM3_350Q_HANKEL_SOFT_PREDICTIVE_STATE_CEILING_V1"
작업공간 = Path(__file__).resolve().parent
말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
어휘파일 = 작업공간 / "_glim3_322a_local/glim3_322a_vocabulary_addresses.json.gz"
카드 = 작업공간 / "GLIM3_350Q_행켈연성예측상태_정보상한카드.md"
스모크결과 = 작업공간 / "_glim3_350q_local/glim3_350q_actual_type_smoke.json"
공식결과 = 작업공간 / "_glim3_350q_local/glim3_350q_hankel_ceiling_results.json"

어휘폭 = 30_000
공식바이트 = 20_000_000
스모크바이트 = 2_000_000
차수 = 32
질의상한 = 512
스모크질의상한 = 48
행뒤섞기씨앗 = 350_201
열뒤섞기씨앗 = 350_202
SVD씨앗 = 350_101
붓스트랩씨앗 = 350_701
붓스트랩수 = 5_000


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 조각 in iter(lambda: 손잡이.read(1 << 20), b""):
            해시.update(조각)
    return 해시.hexdigest()


def 원자JSON쓰기(경로: Path, 내용: dict[str, Any]) -> str:
    경로.parent.mkdir(parents=True, exist_ok=True)
    원시 = (json.dumps(내용, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    임시 = 경로.with_suffix(경로.suffix + ".tmp")
    임시.write_bytes(원시)
    임시.replace(경로)
    return hashlib.sha256(원시).hexdigest()


def 어휘읽기() -> tuple[list[str], list[str], dict[str, int], dict[str, int]]:
    with gzip.open(어휘파일, "rt", encoding="utf-8") as 손잡이:
        자료 = json.load(손잡이)
    낱말들 = 자료["words"]
    주소들 = 자료["address_hex"]
    if len(낱말들) != 어휘폭 or len(주소들) != 어휘폭:
        raise RuntimeError("30,000 고정어휘 계약 불일치")
    충돌 = len(주소들) - len(set(주소들))
    길이오류 = sum(
        int(int.from_bytes(bytes.fromhex(주소)[:2], "little") != len(낱말))
        for 낱말, 주소 in zip(낱말들, 주소들)
    )
    if 충돌 or 길이오류:
        raise RuntimeError(f"GLIM 주소 계약 실패 충돌={충돌} 길이={길이오류}")
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    주소순서목록 = sorted(range(어휘폭), key=lambda 번호: bytes.fromhex(주소들[번호]))
    주소순위 = {번호: 순위 for 순위, 번호 in enumerate(주소순서목록)}
    return 낱말들, 주소들, 낱말번호, 주소순위


def 한글낱말번호(원시: bytes, 낱말번호: dict[str, int]) -> list[int]:
    문장 = 원시.decode("utf-8", "ignore").strip()
    if len(문장) < 10:
        return []
    결과: list[int] = []
    for 토큰 in 문장.split():
        낱말 = "".join(글자 for 글자 in 토큰 if 0xAC00 <= ord(글자) <= 0xD7A3)
        번호 = 낱말번호.get(낱말)
        if 번호 is not None:
            결과.append(번호)
    return 결과


def 목록번호(사전: dict[tuple[int, int], int], 목록: list[tuple[int, int]], 값: tuple[int, int]) -> int:
    번호 = 사전.get(값)
    if 번호 is None:
        번호 = len(목록)
        사전[값] = 번호
        목록.append(값)
    return 번호


def 자료읽기(바이트한도: int, 낱말번호: dict[str, int]) -> dict[str, Any]:
    시작 = time.perf_counter()
    행번호: dict[tuple[int, int], int] = {}
    열번호: dict[tuple[int, int], int] = {}
    행목록: list[tuple[int, int]] = []
    열목록: list[tuple[int, int]] = []
    행합: list[int] = []
    열합: list[int] = []
    모서리 = Counter()
    낱말빈도 = np.zeros(어휘폭, dtype=np.int64)
    나감합 = np.zeros(어휘폭, dtype=np.int64)
    들어옴합 = np.zeros(어휘폭, dtype=np.int64)
    쌍횟수 = Counter()
    삼항관측: set[int] = set()
    개발문서: list[tuple[str, list[int]]] = []
    독립문서수 = 0
    문서해시들 = [set() for _ in range(10)]
    중복 = 0
    읽은바이트 = 0
    원시행 = 0

    with 말뭉치.open("rb") as 손잡이:
        while 읽은바이트 < 바이트한도:
            원시 = 손잡이.readline()
            if not 원시:
                break
            if 읽은바이트 + len(원시) > 바이트한도:
                원시 = 원시[: 바이트한도 - 읽은바이트]
            읽은바이트 += len(원시)
            원시행 += 1
            정규 = 원시.strip()
            if not 정규:
                continue
            해시원시 = hashlib.sha256(정규).digest()
            접기 = int.from_bytes(해시원시[:8], "big") % 10
            해시16 = 해시원시.hex()
            if 해시16 in 문서해시들[접기]:
                중복 += 1
                continue
            문서해시들[접기].add(해시16)
            if 접기 == 1:
                독립문서수 += 1
                continue
            번호열 = 한글낱말번호(원시, 낱말번호)
            if len(번호열) < 3:
                continue
            if 접기 == 0:
                개발문서.append((해시16, 번호열))
                continue

            np.add.at(낱말빈도, 번호열, 1)
            for 앞, 뒤 in zip(번호열, 번호열[1:]):
                열쇠 = 앞 * 어휘폭 + 뒤
                쌍횟수[열쇠] += 1
                나감합[앞] += 1
                들어옴합[뒤] += 1
            for 앞, 가운데, 뒤 in zip(번호열, 번호열[1:], 번호열[2:]):
                삼항관측.add((앞 * 어휘폭 + 가운데) * 어휘폭 + 뒤)
            for a, b, c, d in zip(번호열, 번호열[1:], 번호열[2:], 번호열[3:]):
                행 = 목록번호(행번호, 행목록, (a, b))
                if 행 == len(행합):
                    행합.append(0)
                열 = 목록번호(열번호, 열목록, (c, d))
                if 열 == len(열합):
                    열합.append(0)
                모서리[(행 << 32) | 열] += 1
                행합[행] += 1
                열합[열] += 1

    교집합 = 0
    for 왼쪽 in range(10):
        for 오른쪽 in range(왼쪽 + 1, 10):
            교집합 += len(문서해시들[왼쪽] & 문서해시들[오른쪽])
    return {
        "row_index": 행번호,
        "column_index": 열번호,
        "rows": 행목록,
        "columns": 열목록,
        "row_total": np.asarray(행합, dtype=np.int64),
        "column_total": np.asarray(열합, dtype=np.int64),
        "edges": 모서리,
        "word_frequency": 낱말빈도,
        "out_total": 나감합,
        "in_total": 들어옴합,
        "pair_counts": 쌍횟수,
        "triple_seen": 삼항관측,
        "development_documents": 개발문서,
        "independent_documents_unparsed": 독립문서수,
        "audit": {
            "bytes_read": 읽은바이트,
            "raw_lines": 원시행,
            "split_documents": [len(값) for 값 in 문서해시들],
            "document_hash_intersections": 교집합,
            "duplicates_removed": 중복,
            "train_rows": len(행목록),
            "train_columns": len(열목록),
            "raw_hankel_edges": len(모서리),
            "train_pairs": len(쌍횟수),
            "train_triples": len(삼항관측),
            "development_documents": len(개발문서),
            "independent_documents_unparsed": 독립문서수,
            "scan_seconds": time.perf_counter() - 시작,
        },
    }


def 행켈만들기(자료: dict[str, Any]) -> sparse.csr_matrix:
    행합 = 자료["row_total"]
    열합 = 자료["column_total"]
    전체 = int(sum(자료["edges"].values()))
    행들: list[int] = []
    열들: list[int] = []
    값들: list[int] = []
    for 열쇠, 횟수 in 자료["edges"].items():
        행 = int(열쇠 >> 32)
        열 = int(열쇠 & 0xFFFFFFFF)
        값 = q8_log2_ratio(int(횟수) * 전체, int(행합[행]) * int(열합[열]))
        if 값 > 0:
            행들.append(행)
            열들.append(열)
            값들.append(값)
    행렬 = sparse.coo_matrix(
        (
            np.asarray(값들, dtype=np.float64),
            (np.asarray(행들, dtype=np.int32), np.asarray(열들, dtype=np.int32)),
        ),
        shape=(len(행합), len(열합)),
    ).tocsr()
    행렬.sum_duplicates()
    행렬.sort_indices()
    return 행렬


def 질의만들기(자료: dict[str, Any], 상한: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    행번호 = 자료["row_index"]
    행합 = 자료["row_total"]
    열첫낱말 = {첫 for 첫, _ in 자료["columns"]}
    쌍횟수 = 자료["pair_counts"]
    삼항관측 = 자료["triple_seen"]
    후보: list[dict[str, Any]] = []
    본삼항: set[tuple[int, int, int]] = set()
    직접쌍누출 = 0
    삼항누출 = 0
    for 문서해시, 번호열 in sorted(자료["development_documents"]):
        for 위치, (a, b, c) in enumerate(zip(번호열, 번호열[1:], 번호열[2:])):
            행 = 행번호.get((a, b))
            if 행 is None or 행합[행] < 2 or c not in 열첫낱말:
                continue
            쌍열쇠 = b * 어휘폭 + c
            삼항열쇠 = (a * 어휘폭 + b) * 어휘폭 + c
            if 쌍열쇠 in 쌍횟수:
                직접쌍누출 += 1
                continue
            if 삼항열쇠 in 삼항관측:
                삼항누출 += 1
                continue
            키 = (a, b, c)
            if 키 in 본삼항:
                continue
            본삼항.add(키)
            후보.append(
                {
                    "document_sha256": 문서해시,
                    "position": 위치,
                    "first": a,
                    "last": b,
                    "target": c,
                    "row": 행,
                }
            )
    질의 = 후보[:상한]
    return 질의, {
        "eligible_unique": len(후보),
        "queries": len(질의),
        "unique_rows": len({항목["row"] for 항목 in 질의}),
        "unique_targets": len({항목["target"] for 항목 in 질의}),
        "excluded_direct_pair_rows": 직접쌍누출,
        "excluded_seen_triple_rows": 삼항누출,
        "selected_pair_leaks": sum(
            int(항목["last"] * 어휘폭 + 항목["target"] in 쌍횟수) for 항목 in 질의
        ),
        "selected_triple_leaks": sum(
            int((항목["first"] * 어휘폭 + 항목["last"]) * 어휘폭 + 항목["target"] in 삼항관측)
            for 항목 in 질의
        ),
    }


def 거친로그칸(값: int) -> int:
    return max(0, int(값).bit_length() - 1) // 2


def 칸전단사(칸열쇠들: list[tuple[int, ...]], 씨앗: int) -> tuple[np.ndarray, dict[str, Any]]:
    칸들: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for 번호, 열쇠 in enumerate(칸열쇠들):
        칸들[열쇠].append(번호)
    사상 = np.arange(len(칸열쇠들), dtype=np.int64)
    난수 = random.Random(씨앗)
    고정 = 0
    for 열쇠 in sorted(칸들):
        구성원 = sorted(칸들[열쇠])
        if len(구성원) < 2:
            고정 += 1
            continue
        복사 = list(구성원)
        for 위치 in range(len(복사) - 1, 0, -1):
            다른 = 난수.randrange(위치)
            복사[위치], 복사[다른] = 복사[다른], 복사[위치]
        for 원본, 대체 in zip(구성원, 복사):
            사상[원본] = 대체
    실제고정 = int(np.count_nonzero(사상 == np.arange(len(사상))))
    return 사상, {
        "bins": len(칸들),
        "items": len(사상),
        "singleton_bins": 고정,
        "fixed_items": 실제고정,
        "fixed_rate": 실제고정 / max(1, len(사상)),
    }


def 행켈분해(행렬: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    실제차수 = min(차수, min(행렬.shape) - 1)
    if 실제차수 < 차수:
        raise RuntimeError(f"행켈 유효차수 부족: {실제차수}")
    U, S, VT = svds(
        행렬,
        k=실제차수,
        which="LM",
        solver="arpack",
        rng=np.random.default_rng(SVD씨앗),
    )
    순서 = np.argsort(S)[::-1]
    return U[:, 순서], S[순서], VT[순서]


def 후보상태(VT: np.ndarray, 열목록: list[tuple[int, int]], 열사상: np.ndarray | None = None) -> np.ndarray:
    상태 = np.zeros((어휘폭, VT.shape[0]), dtype=np.float64)
    첫낱말 = np.asarray([첫 for 첫, _ in 열목록], dtype=np.int32)
    값 = VT.T if 열사상 is None else VT[:, 열사상].T
    np.add.at(상태, 첫낱말, 값)
    return 상태


def 연결장(자료: dict[str, Any]) -> sparse.csr_matrix:
    전체 = int(sum(자료["pair_counts"].values()))
    행들: list[int] = []
    열들: list[int] = []
    값들: list[int] = []
    for 열쇠, 횟수 in 자료["pair_counts"].items():
        앞, 뒤 = divmod(int(열쇠), 어휘폭)
        값 = q8_log2_ratio(
            int(횟수) * 전체,
            int(자료["out_total"][앞]) * int(자료["in_total"][뒤]),
        )
        if 값 > 0:
            행들.append(앞)
            열들.append(뒤)
            값들.append(값)
    그래프 = sparse.coo_matrix(
        (
            np.asarray(값들, dtype=np.int64),
            (np.asarray(행들, dtype=np.int32), np.asarray(열들, dtype=np.int32)),
        ),
        shape=(어휘폭, 어휘폭),
    ).tocsr()
    그래프.sum_duplicates()
    그래프.sort_indices()
    return 그래프


def CCTC점수(그래프: sparse.csr_matrix, 실마리: int) -> np.ndarray:
    상태 = 그래프.getrow(실마리) @ 그래프.T
    점수 = 상태 @ 그래프
    return np.asarray(점수.toarray()[0], dtype=np.float64)


def AUC_top100(점수: np.ndarray, 목표: int) -> tuple[float, float]:
    목표점수 = float(점수[목표])
    작음 = int(np.count_nonzero(점수 < 목표점수))
    같음 = int(np.count_nonzero(점수 == 목표점수)) - 1
    큼 = int(np.count_nonzero(점수 > 목표점수))
    AUC = (작음 + 0.5 * 같음) / (len(점수) - 1)
    top100 = min(1.0, max(0.0, (100 - 큼) / max(1, 같음 + 1)))
    return float(AUC), float(top100)


def 문서묶음붓스트랩(질의: list[dict[str, Any]], 차이: list[float]) -> dict[str, float | int]:
    묶음: dict[str, list[float]] = defaultdict(list)
    for 항목, 값 in zip(질의, 차이):
        묶음[항목["document_sha256"]].append(float(값))
    문서들 = sorted(묶음)
    난수 = np.random.default_rng(붓스트랩씨앗)
    표본 = np.empty(붓스트랩수, dtype=np.float64)
    for 반복 in range(붓스트랩수):
        고름 = 난수.integers(0, len(문서들), len(문서들))
        값들: list[float] = []
        for 번호 in 고름:
            값들.extend(묶음[문서들[int(번호)]])
        표본[반복] = float(np.mean(값들))
    return {
        "document_groups": len(문서들),
        "samples": 붓스트랩수,
        "mean_query_weighted": float(np.mean(차이)),
        "ci95_low": float(np.quantile(표본, 0.025)),
        "ci95_high": float(np.quantile(표본, 0.975)),
    }


def 실행(스모크: bool) -> dict[str, Any]:
    시작 = time.perf_counter()
    낱말들, 주소들, 낱말번호, 주소순위 = 어휘읽기()
    자료 = 자료읽기(스모크바이트 if 스모크 else 공식바이트, 낱말번호)
    행렬 = 행켈만들기(자료)
    질의, 질의감사 = 질의만들기(
        자료, 스모크질의상한 if 스모크 else 질의상한
    )
    U, S, VT = 행켈분해(행렬)
    행상태 = U * S
    주력후보상태 = 후보상태(VT, 자료["columns"])

    행비영차수 = np.diff(행렬.indptr)
    열행렬 = 행렬.tocsc()
    열비영차수 = np.diff(열행렬.indptr)
    행칸 = [
        (
            거친로그칸(자료["row_total"][번호]),
            거친로그칸(행비영차수[번호]),
            거친로그칸(자료["word_frequency"][끝]),
        )
        for 번호, (_, 끝) in enumerate(자료["rows"])
    ]
    열칸 = [
        (
            거친로그칸(자료["column_total"][번호]),
            거친로그칸(열비영차수[번호]),
            거친로그칸(자료["word_frequency"][첫]),
        )
        for 번호, (첫, _) in enumerate(자료["columns"])
    ]
    행사상, 행뒤섞기감사 = 칸전단사(행칸, 행뒤섞기씨앗)
    열사상, 열뒤섞기감사 = 칸전단사(열칸, 열뒤섞기씨앗)
    열뒤섞기후보상태 = 후보상태(VT, 자료["columns"], 열사상)

    질의행 = np.asarray([항목["row"] for 항목 in 질의], dtype=np.int64)
    주력점수행 = 행상태[질의행] @ 주력후보상태.T if 질의 else np.empty((0, 어휘폭))
    행뒤섞기점수행 = 행상태[행사상[질의행]] @ 주력후보상태.T if 질의 else np.empty((0, 어휘폭))
    열뒤섞기점수행 = 행상태[질의행] @ 열뒤섞기후보상태.T if 질의 else np.empty((0, 어휘폭))
    목표상태비영 = float(
        np.mean([np.linalg.norm(주력후보상태[항목["target"]]) > 0 for 항목 in 질의])
    ) if 질의 else 0.0
    행사이차이 = float(
        np.mean([
            not np.array_equal(np.argsort(주력), np.argsort(대조))
            for 주력, 대조 in zip(주력점수행, 행뒤섞기점수행)
        ])
    ) if 질의 else 0.0
    열사이차이 = float(
        np.mean([
            not np.array_equal(np.argsort(주력), np.argsort(대조))
            for 주력, 대조 in zip(주력점수행, 열뒤섞기점수행)
        ])
    ) if 질의 else 0.0

    직접관문 = {
        "document_overlap_zero": 자료["audit"]["document_hash_intersections"] == 0,
        "positive_hankel_edges_ge_100000": 스모크 or 행렬.nnz >= 100_000,
        "effective_rank_ge_32": len(S) >= 32 and float(S[-1]) > 0,
        "queries_ge_256": 스모크 or 질의감사["queries"] >= 256,
        "unique_rows_ge_256": 스모크 or 질의감사["unique_rows"] >= 256,
        "unique_targets_ge_128": 스모크 or 질의감사["unique_targets"] >= 128,
        "target_state_nonzero_ge_080": 목표상태비영 >= 0.80,
        "row_deranged_rank_difference_ge_080": 행사이차이 >= 0.80,
        "column_deranged_rank_difference_ge_080": 열사이차이 >= 0.80,
        "row_fixed_rate_le_010": 행뒤섞기감사["fixed_rate"] <= 0.10,
        "column_fixed_rate_le_010": 열뒤섞기감사["fixed_rate"] <= 0.10,
        "selected_pair_and_triple_leaks_zero": (
            질의감사["selected_pair_leaks"] == 0 and 질의감사["selected_triple_leaks"] == 0
        ),
    }
    직접통과 = all(직접관문.values())
    성능: dict[str, Any] | None = None
    성능관문: dict[str, bool] | None = None
    판정 = "GLIM3_350Q_HANKEL_SOFT_STATE_DIRECT_PASS"

    if 스모크:
        판정 = "GLIM3_350Q_ACTUAL_TYPE_SMOKE_PASS" if 직접통과 else "GLIM3_350Q_ACTUAL_TYPE_SMOKE_FAIL"
    elif not 직접통과:
        판정 = "GLIM3_350Q_HANKEL_SOFT_STATE_NO_SCORE"
    else:
        그래프 = 연결장(자료)
        나감종류 = np.diff(그래프.indptr).astype(np.float64)
        주소벡터 = np.asarray([어휘폭 - 주소순위[번호] for 번호 in range(어휘폭)], dtype=np.float64)
        후보전용 = {
            "word_frequency": 자료["word_frequency"].astype(np.float64),
            "continuation_types": 나감종류,
            "shorter_word": np.asarray([-len(낱말) for 낱말 in 낱말들], dtype=np.float64),
            "longer_word": np.asarray([len(낱말) for 낱말 in 낱말들], dtype=np.float64),
            "address_order": 주소벡터,
            "reverse_address_order": -주소벡터,
        }
        팔이름 = [
            "main", "row_deranged", "column_deranged",
            "last_cctc", "first_cctc", "pairwise_rank_sum", *후보전용,
        ]
        AUC들: dict[str, list[float]] = {이름: [] for 이름 in 팔이름}
        top100들: dict[str, list[float]] = {이름: [] for 이름 in 팔이름}
        CCTC캐시: dict[int, np.ndarray] = {}
        for 번호, 항목 in enumerate(질의):
            for 실마리 in (항목["first"], 항목["last"]):
                if 실마리 not in CCTC캐시:
                    CCTC캐시[실마리] = CCTC점수(그래프, 실마리)
            첫CCTC = CCTC캐시[항목["first"]]
            끝CCTC = CCTC캐시[항목["last"]]
            순위합 = rankdata(첫CCTC) + rankdata(끝CCTC)
            점수표 = {
                "main": 주력점수행[번호],
                "row_deranged": 행뒤섞기점수행[번호],
                "column_deranged": 열뒤섞기점수행[번호],
                "last_cctc": 끝CCTC,
                "first_cctc": 첫CCTC,
                "pairwise_rank_sum": 순위합,
                **후보전용,
            }
            for 이름, 점수 in 점수표.items():
                auc, top100 = AUC_top100(점수, 항목["target"])
                AUC들[이름].append(auc)
                top100들[이름].append(top100)
        평균AUC = {이름: float(np.mean(값)) for 이름, 값 in AUC들.items()}
        평균top100 = {이름: float(np.mean(값)) for 이름, 값 in top100들.items()}
        최강후보 = max(후보전용, key=lambda 이름: 평균AUC[이름])
        최강CCTC = max(("last_cctc", "first_cctc", "pairwise_rank_sum"), key=lambda 이름: 평균AUC[이름])
        최강뒤섞기 = max(("row_deranged", "column_deranged"), key=lambda 이름: 평균AUC[이름])
        뒤섞기차이 = [
            주력 - 대조 for 주력, 대조 in zip(AUC들["main"], AUC들[최강뒤섞기])
        ]
        붓스트랩 = 문서묶음붓스트랩(질의, 뒤섞기차이)
        성능 = {
            "queries": len(질의),
            "auc": 평균AUC,
            "top100_expected_recall": 평균top100,
            "strongest_candidate_only": 최강후보,
            "strongest_cctc": 최강CCTC,
            "strongest_deranged": 최강뒤섞기,
            "main_minus_candidate_auc": 평균AUC["main"] - 평균AUC[최강후보],
            "main_minus_cctc_auc": 평균AUC["main"] - 평균AUC[최강CCTC],
            "main_minus_deranged_auc": 평균AUC["main"] - 평균AUC[최강뒤섞기],
            "main_minus_candidate_top100": 평균top100["main"] - 평균top100[최강후보],
            "main_minus_cctc_top100": 평균top100["main"] - 평균top100[최강CCTC],
            "document_bootstrap_vs_strongest_deranged": 붓스트랩,
        }
        성능관문 = {
            "main_auc_ge_082": 평균AUC["main"] >= 0.82,
            "main_minus_candidate_auc_ge_003": 성능["main_minus_candidate_auc"] >= 0.03,
            "main_minus_cctc_auc_ge_002": 성능["main_minus_cctc_auc"] >= 0.02,
            "main_minus_deranged_auc_ge_005": 성능["main_minus_deranged_auc"] >= 0.05,
            "deranged_bootstrap_low_gt_zero": 붓스트랩["ci95_low"] > 0,
            "main_minus_candidate_top100_ge_002": 성능["main_minus_candidate_top100"] >= 0.02,
            "main_minus_cctc_top100_ge_002": 성능["main_minus_cctc_top100"] >= 0.02,
        }
        판정 = (
            "GLIM3_350Q_HANKEL_SOFT_PREDICTIVE_STATE_CEILING_PASS"
            if all(성능관문.values())
            else "GLIM3_350Q_HANKEL_SOFT_PREDICTIVE_STATE_CEILING_FAIL"
        )

    결과 = {
        "code_version": 코드버전,
        "verdict": 판정,
        "smoke": 스모크,
        "source": {
            "corpus": str(말뭉치),
            "vocabulary": str(어휘파일),
            "vocabulary_sha256": 파일해시(어휘파일),
            "card": str(카드),
            "card_sha256": 파일해시(카드),
            "code_sha256": 파일해시(Path(__file__).resolve()),
        },
        "configuration": {
            "byte_limit": 스모크바이트 if 스모크 else 공식바이트,
            "rank": 차수,
            "query_limit": 스모크질의상한 if 스모크 else 질의상한,
            "split": {"B_development": 0, "C_independent": 1, "A_train": "2..9"},
        },
        "data_audit": 자료["audit"],
        "hankel": {
            "shape": list(행렬.shape),
            "positive_edges": int(행렬.nnz),
            "singular_values": [float(값) for 값 in S],
        },
        "query_audit": 질의감사,
        "row_derangement": 행뒤섞기감사,
        "column_derangement": 열뒤섞기감사,
        "direct_metrics": {
            "target_state_nonzero_rate": 목표상태비영,
            "row_deranged_rank_difference": 행사이차이,
            "column_deranged_rank_difference": 열사이차이,
        },
        "direct_gates": 직접관문,
        "performance": 성능,
        "performance_gates": 성능관문,
        "c_independent_labels_scored": 0,
        "elapsed_seconds": time.perf_counter() - 시작,
        "claim_boundary": "부동소수 SVD 번역가치 상한이며 GLIM 정수학습·BPC·자유생성 증거가 아니다.",
    }
    원자JSON쓰기(스모크결과 if 스모크 else 공식결과, 결과)
    return 결과


def main() -> None:
    인수 = argparse.ArgumentParser()
    인수.add_argument("--smoke", action="store_true")
    설정 = 인수.parse_args()
    결과 = 실행(설정.smoke)
    print(
        "[VERDICT]",
        json.dumps(
            {
                "verdict": 결과["verdict"],
                "hankel_edges": 결과["hankel"]["positive_edges"],
                "queries": 결과["query_audit"]["queries"],
                "performance": 결과["performance"],
                "elapsed_seconds": 결과["elapsed_seconds"],
            },
            ensure_ascii=False,
        ),
    )


if __name__ == "__main__":
    main()

