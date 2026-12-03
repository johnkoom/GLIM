#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 366P — 제목·본문 단조압축 흔적으로 엄격미본 NOVEL을 고른다.

학습은 exact GLIM 낱말주소, 정수 qPPMI, 희소 정수 R R^T R뿐이다.
역전파·실수 학습·외부 사전학습 모델은 사용하지 않는다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import time
from typing import Any

import numpy as np
from scipy import sparse

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137


코드버전 = "GLIM3_366P_MONOTONE_COMPRESSION_NOVEL_CCTC_DIRECT_V1"
기본원장 = Path(r"D:\GLIM_CORPUS_J25\working\lm_records.sqlite3")
기본카드 = Path("GLIM3_366P_제목본문_단조압축흔적_NOVEL미본_직접카드.md")
기본출력 = Path("_glim3_366p_local")
예상원장바이트 = 4_262_883_328
예상신문문서 = 331_974
표본나머지 = 0
표본법 = 100
시험법 = 5
최소지지 = 4
최소정확쌍 = 4
PPMI감쇠 = 3
PPMI최대 = 15
로그소수비트 = 40
로그작업비트 = 64
씨앗들 = (366_201, 366_202, 366_203)
붓스트랩횟수 = 2_000
연기문서수 = 512


def 진행(표지: str, **값: Any) -> None:
    print(f"[{표지}] " + " ".join(f"{k}={v}" for k, v in 값.items()), flush=True)


def 파일해시(경로: Path) -> str:
    h = hashlib.sha256()
    with 경로.open("rb") as f:
        for 조각 in iter(lambda: f.read(1 << 20), b""):
            h.update(조각)
    return h.hexdigest()


def 해시정수(표지: str, 값: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{표지}|{값}".encode("utf-8")).digest()[:8], "big")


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


def 한글낱말열(문자열: str) -> list[str]:
    결과 = []
    for 토막 in str(문자열).split():
        낱말 = "".join(ch for ch in 토막 if "가" <= ch <= "힣")
        if 낱말:
            결과.append(낱말)
    return 결과


def LCS일치(제목: list[str], 본문: list[str]) -> list[tuple[int, int]]:
    """뒤쪽 일치 우선, 불일치 동점은 제목축 우선 삭제인 고정 LCS."""
    m, n = len(제목), len(본문)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        앞 = dp[i - 1]
        지금 = dp[i]
        낱말 = 제목[i - 1]
        for j in range(1, n + 1):
            if 낱말 == 본문[j - 1]:
                지금[j] = 앞[j - 1] + 1
            else:
                위, 왼쪽 = 앞[j], 지금[j - 1]
                지금[j] = 위 if 위 >= 왼쪽 else 왼쪽
    i, j = m, n
    일치 = []
    while i > 0 and j > 0:
        if 제목[i - 1] == 본문[j - 1] and dp[i][j] == dp[i - 1][j - 1] + 1:
            일치.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    일치.reverse()
    return 일치


def 문서흔적(문서해시: str, 원문: str) -> dict[str, Any] | None:
    if "\n\n" not in 원문:
        return None
    원제목, 원본문 = 원문.split("\n\n", 1)
    원제목길이, 원본문길이 = len(원제목.split()), len(원본문.split())
    if not (2 <= 원제목길이 <= 40 and 20 <= 원본문길이 <= 2000):
        return None
    제목, 본문 = 한글낱말열(원제목), 한글낱말열(원본문)
    if len(제목) < 2 or len(본문) < 10:
        return None
    일치 = LCS일치(제목, 본문)
    제목일치 = {i: j for i, j in 일치}
    본문집합 = set(본문)
    질의 = []
    for i, 표적 in enumerate(제목):
        if i in 제목일치 or 표적 in 본문집합:
            continue
        왼쪽 = [(ti, bj) for ti, bj in 일치 if ti < i]
        오른쪽 = [(ti, bj) for ti, bj in 일치 if ti > i]
        if not 왼쪽 and not 오른쪽:
            continue
        시작 = 왼쪽[-1][1] + 1 if 왼쪽 else 0
        끝 = 오른쪽[0][1] if 오른쪽 else len(본문)
        국소 = tuple(dict.fromkeys(본문[시작:끝]))
        if not 국소:
            continue
        첫부분 = tuple(dict.fromkeys(본문[: max(1, 끝 - 시작)]))
        질의.append({"target": 표적, "local": 국소, "lead": 첫부분})
    return {
        "doc_hash": 문서해시,
        "title": tuple(제목),
        "body": tuple(본문),
        "lcs": tuple(일치),
        "queries": 질의,
    }


def 자료읽기(원장: Path, 연기: bool, 마감: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if 원장.stat().st_size != 예상원장바이트:
        raise RuntimeError("J25 SQLite 원장 바이트 불일치")
    con = sqlite3.connect(f"file:{원장}?mode=ro", uri=True)
    try:
        신문수 = int(con.execute("SELECT count(*) FROM selected WHERE source='newspaper'").fetchone()[0])
        if 신문수 != 예상신문문서:
            raise RuntimeError("selected newspaper 모집단 수 불일치")
        표본해시 = []
        훑은수 = 0
        for ordinal, text_hash in con.execute(
            "SELECT ordinal,text_hash FROM selected WHERE source='newspaper' ORDER BY ordinal"
        ):
            훑은수 += 1
            text_hash = str(text_hash)
            if 연기:
                if len(표본해시) < 연기문서수:
                    표본해시.append(text_hash)
                else:
                    break
            elif 해시정수("366P-SAMPLE", text_hash) % 표본법 == 표본나머지:
                표본해시.append(text_hash)
            if time.perf_counter() > 마감:
                raise TimeoutError("366P 표본선택 벽시계 초과")
        문서들 = []
        제외 = collections.Counter()
        for 번호, text_hash in enumerate(표본해시, 1):
            행 = con.execute("SELECT text FROM lm_records WHERE text_hash=?", (text_hash,)).fetchone()
            if 행 is None:
                제외["missing_text"] += 1
                continue
            흔적 = 문서흔적(text_hash, str(행[0]))
            if 흔적 is None:
                제외["invalid_contract"] += 1
                continue
            흔적["split"] = "test" if 해시정수("366P-SPLIT", text_hash) % 시험법 == 0 else "train"
            문서들.append(흔적)
            if 번호 % 512 == 0 and time.perf_counter() > 마감:
                raise TimeoutError("366P 문서흔적 벽시계 초과")
    finally:
        con.close()
    명단해시 = hashlib.sha256("\n".join(표본해시).encode("ascii")).hexdigest()
    return 문서들, {
        "population_newspaper_documents": 신문수,
        "hashes_scanned": 훑은수,
        "sample_hashes": len(표본해시),
        "sample_rate": len(표본해시) / 신문수,
        "usable_documents": len(문서들),
        "train_documents": sum(d["split"] == "train" for d in 문서들),
        "test_documents": sum(d["split"] == "test" for d in 문서들),
        "sample_manifest_sha256": 명단해시,
        "exclusions": dict(제외),
    }


def 주소감사(낱말들: set[str]) -> tuple[dict[str, bytes], dict[str, int]]:
    주소표: dict[str, bytes] = {}
    역표: dict[bytes, str] = {}
    충돌 = 왕복 = 0
    for 낱말 in sorted(낱말들):
        주소 = g137.word_address(낱말)
        if 주소 in 역표 and 역표[주소] != 낱말:
            충돌 += 1
        역표[주소] = 낱말
        왕복 += int(g137.restore_word(주소) != 낱말)
        주소표[낱말] = 주소
    return 주소표, {"unique_words": len(낱말들), "unique_addresses": len(역표), "collisions": 충돌, "roundtrip_errors": 왕복}


def 로그비율Q40(분자: int, 분모: int) -> int:
    if 분자 <= 분모 or 분자 <= 0 or 분모 <= 0:
        return 0
    지수 = 분자.bit_length() - 분모.bit_length()
    if 분자 < (분모 << 지수):
        지수 -= 1
    정규 = (분자 << 로그작업비트) // (분모 << 지수)
    하나, 둘 = 1 << 로그작업비트, 2 << 로그작업비트
    결과, 값 = 지수 << 로그소수비트, 정규
    for 자리 in range(로그소수비트):
        값 = (값 * 값) >> 로그작업비트
        if 값 >= 둘:
            값 >>= 1
            결과 |= 1 << (로그소수비트 - 1 - 자리)
    return 결과


def 짝수반올림(분자: int, 분모: int) -> int:
    몫, 나머지 = divmod(분자, 분모)
    두배 = 나머지 * 2
    if 두배 > 분모 or (두배 == 분모 and 몫 & 1):
        몫 += 1
    return 몫


def qPPMI(횟수: int, 전체: int, 행합: int, 열합: int) -> int:
    if 횟수 < 최소정확쌍 or 전체 <= 0 or 행합 <= 0 or 열합 <= 0:
        return 0
    로그 = 로그비율Q40(횟수 * 전체, 행합 * 열합)
    if 로그 <= 0:
        return 0
    양자 = 짝수반올림(로그 * 횟수 * 2, (횟수 + PPMI감쇠) << 로그소수비트)
    return max(0, min(PPMI최대, 양자))


def 학습행들(문서들: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], collections.Counter[str]]:
    행들 = []
    지지: collections.Counter[str] = collections.Counter()
    for 문서 in 문서들:
        if 문서["split"] != "train":
            continue
        문서표적 = set()
        for q in 문서["queries"]:
            행들.append({
                "doc_hash": 문서["doc_hash"], "target": q["target"],
                "local": q["local"], "lead": q["lead"],
                "global": tuple(dict.fromkeys(문서["body"])),
            })
            문서표적.add(q["target"])
        지지.update(문서표적)
    return 행들, 지지


def 쌍세기(행들: list[dict[str, Any]], 지지: collections.Counter[str], 팔: str) -> collections.Counter[tuple[str, str]]:
    쌍: collections.Counter[tuple[str, str]] = collections.Counter()
    for 행 in 행들:
        표적 = 행["target"]
        if 지지[표적] < 최소지지:
            continue
        for 문맥 in set(행[팔]):
            if 문맥 != 표적:
                쌍[(문맥, 표적)] += 1
    return 쌍


def 장만들기(
    쌍: collections.Counter[tuple[str, str]],
    문맥번호: dict[str, int], 표적번호: dict[str, int],
) -> sparse.csr_matrix:
    행합: collections.Counter[str] = collections.Counter()
    열합: collections.Counter[str] = collections.Counter()
    전체 = 0
    for (문맥, 표적), 횟수 in 쌍.items():
        행합[문맥] += 횟수
        열합[표적] += 횟수
        전체 += 횟수
    행, 열, 값 = [], [], []
    for (문맥, 표적), 횟수 in 쌍.items():
        if 문맥 not in 문맥번호 or 표적 not in 표적번호:
            continue
        가중 = qPPMI(횟수, 전체, 행합[문맥], 열합[표적])
        if 가중 > 0:
            행.append(문맥번호[문맥]); 열.append(표적번호[표적]); 값.append(가중)
    장 = sparse.coo_matrix((np.asarray(값, dtype=np.int64), (행, 열)), shape=(len(문맥번호), len(표적번호)), dtype=np.int64).tocsr()
    장.sum_duplicates(); 장.sort_indices()
    return 장


def 순환배선(표적들: list[str], 지지: collections.Counter[str], 씨앗: int) -> dict[str, str]:
    칸 = collections.defaultdict(list)
    for t in 표적들:
        칸[(len(t), int(지지[t]).bit_length())].append(t)
    난수 = random.Random(씨앗)
    배선 = {}
    for 구성원 in 칸.values():
        if len(구성원) < 2:
            continue
        순환 = sorted(구성원)
        난수.shuffle(순환)
        for i, t in enumerate(순환):
            배선[t] = 순환[(i + 1) % len(순환)]
    return 배선


def 열뒤섞기(장: sparse.csr_matrix, 표적들: list[str], 표적번호: dict[str, int], 배선: dict[str, str]) -> sparse.csr_matrix:
    coo = 장.tocoo()
    새열 = np.asarray([표적번호[배선.get(표적들[int(c)], 표적들[int(c)])] for c in coo.col], dtype=np.int32)
    결과 = sparse.coo_matrix((coo.data.copy(), (coo.row.copy(), 새열)), shape=장.shape, dtype=np.int64).tocsr()
    결과.sum_duplicates(); 결과.sort_indices()
    return 결과


def CCTC(장: sparse.csr_matrix, 문맥번호들: tuple[int, ...]) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    if not 문맥번호들:
        빈 = sparse.csr_matrix((1, 장.shape[1]), dtype=np.int64)
        return 빈, 빈
    b = sparse.csr_matrix((np.ones(len(문맥번호들), dtype=np.int64), ([0] * len(문맥번호들), 문맥번호들)), shape=(1, 장.shape[0]), dtype=np.int64)
    직접 = (b @ 장).tocsr()
    상태 = (직접 @ 장.T).tocsr()
    점수 = (상태 @ 장).tocsr()
    return 직접, 점수


def 칸점수(벡터: sparse.csr_matrix, 번호: int) -> int:
    return int(벡터[0, 번호])


def 비교값(정답: int, 대조: int) -> int:
    return int(정답 > 대조) - int(정답 < 대조)


def 붓스트랩하한(문서값: dict[str, list[int]], 씨앗: int) -> float:
    성분 = [sum(v) / len(v) for v in 문서값.values() if v]
    if len(성분) < 2:
        return float("-inf")
    난수 = random.Random(씨앗)
    표본평균 = []
    for _ in range(붓스트랩횟수):
        표본평균.append(sum(성분[난수.randrange(len(성분))] for _ in 성분) / len(성분))
    표본평균.sort()
    return float(표본평균[int(0.025 * len(표본평균))])


def 평가(
    문서들: list[dict[str, Any]], 지지: collections.Counter[str],
    쌍들: dict[str, collections.Counter[tuple[str, str]]],
    장들: dict[str, sparse.csr_matrix], 뒤섞기장들: dict[int, sparse.csr_matrix],
    문맥번호: dict[str, int], 표적들: list[str], 표적번호: dict[str, int],
    대체배선들: dict[int, dict[str, str]], 마감: float,
) -> dict[str, Any]:
    기본행 = 0
    씨앗통계 = {씨앗: {팔: [] for 팔 in ("main", "global", "lead", "deranged", "support")} for 씨앗 in 씨앗들}
    문서통계 = {씨앗: collections.defaultdict(list) for 씨앗 in 씨앗들}
    공통행 = 0
    발동행 = 0
    최대점수 = 0
    for 문서 in 문서들:
        if 문서["split"] != "test":
            continue
        전체문맥 = tuple(dict.fromkeys(문서["body"]))
        for q in 문서["queries"]:
            표적 = q["target"]
            if 지지[표적] < 최소지지 or 표적 not in 표적번호:
                continue
            기본행 += 1
            대체들 = [대체배선들[s].get(표적) for s in 씨앗들]
            if any(t is None or t not in 표적번호 for t in 대체들):
                continue
            국소낱말 = tuple(w for w in q["local"] if w in 문맥번호)
            if not 국소낱말:
                continue
            # 정답과 모든 대체낱말은 학습 국소 직접쌍이 정확히 0이어야 한다.
            후보들 = [표적] + [str(t) for t in 대체들]
            if any(any(쌍들["local"].get((w, t), 0) > 0 for w in set(q["local"])) for t in 후보들):
                continue
            국소번호 = tuple(sorted({문맥번호[w] for w in q["local"] if w in 문맥번호}))
            전체번호 = tuple(sorted({문맥번호[w] for w in 전체문맥 if w in 문맥번호}))
            첫번호 = tuple(sorted({문맥번호[w] for w in q["lead"] if w in 문맥번호}))
            직접, 주력 = CCTC(장들["local"], 국소번호)
            _g0, 전체 = CCTC(장들["global"], 전체번호)
            _l0, 첫 = CCTC(장들["lead"], 첫번호)
            뒤섞기점수 = {s: CCTC(뒤섞기장들[s], 국소번호)[1] for s in 씨앗들}
            정답번호 = 표적번호[표적]
            if 칸점수(직접, 정답번호) != 0:
                raise RuntimeError("엄격미본 직접쌍 0 계약 위반")
            공통행 += 1
            주력정답 = 칸점수(주력, 정답번호)
            최대점수 = max(최대점수, 주력정답)
            행발동 = False
            임시 = {}
            for 씨앗, 대체 in zip(씨앗들, 대체들):
                대체번호 = 표적번호[str(대체)]
                팔값 = {
                    "main": 비교값(주력정답, 칸점수(주력, 대체번호)),
                    "global": 비교값(칸점수(전체, 정답번호), 칸점수(전체, 대체번호)),
                    "lead": 비교값(칸점수(첫, 정답번호), 칸점수(첫, 대체번호)),
                    "deranged": 비교값(칸점수(뒤섞기점수[씨앗], 정답번호), 칸점수(뒤섞기점수[씨앗], 대체번호)),
                    "support": 비교값(int(지지[표적]), int(지지[str(대체)])),
                }
                임시[씨앗] = 팔값
                행발동 |= 팔값["main"] != 0
            발동행 += int(행발동)
            for 씨앗 in 씨앗들:
                팔값 = 임시[씨앗]
                for 팔, 값 in 팔값.items():
                    씨앗통계[씨앗][팔].append(값)
                최강값 = max(팔값[p] for p in ("global", "lead", "deranged", "support"))
                문서통계[씨앗][문서["doc_hash"]].append(팔값["main"] - 최강값)
        if time.perf_counter() > 마감:
            raise TimeoutError("366P 평가 벽시계 초과")
    씨앗결과 = []
    for 씨앗 in 씨앗들:
        n = max(1, len(씨앗통계[씨앗]["main"]))
        차이 = {팔: sum(값들) / n for 팔, 값들 in 씨앗통계[씨앗].items()}
        최강팔 = max(("global", "lead", "deranged", "support"), key=lambda p: 차이[p])
        씨앗결과.append({
            "seed": 씨앗, "rows": len(씨앗통계[씨앗]["main"]),
            "choice_difference_by_arm": 차이,
            "strongest_control": 최강팔,
            "main_minus_strongest": 차이["main"] - 차이[최강팔],
            "document_component_bootstrap_lower95": 붓스트랩하한(문서통계[씨앗], 씨앗),
        })
    return {
        "basic_strict_novel_rows": 기본행,
        "common_direct_unseen_rows": 공통행,
        "direct_activation_rows": 발동행,
        "direct_activation_rate": 발동행 / max(1, 공통행),
        "max_observed_main_score": 최대점수,
        "int64_bound_observed": 최대점수 < (1 << 63),
        "seeds": 씨앗결과,
    }


def 실행(args: argparse.Namespace) -> dict[str, Any]:
    시작 = time.perf_counter()
    마감 = 시작 + args.deadline_seconds
    문서들, 자료감사 = 자료읽기(args.database, args.smoke, 마감)
    학습, 지지 = 학습행들(문서들)
    쌍들 = {팔: 쌍세기(학습, 지지, 팔) for 팔 in ("local", "global", "lead")}
    지원표적 = sorted((t for t, n in 지지.items() if n >= 최소지지))
    모든낱말 = set(지원표적)
    for 쌍 in 쌍들.values():
        모든낱말.update(c for c, _t in 쌍)
    주소표, 주소결과 = 주소감사(모든낱말)
    등장문맥 = {c for 쌍 in 쌍들.values() for c, _t in 쌍}
    문맥들 = sorted(등장문맥, key=lambda w: 주소표[w])
    표적들 = sorted(지원표적, key=lambda w: 주소표[w])
    문맥번호 = {w: i for i, w in enumerate(문맥들)}
    표적번호 = {w: i for i, w in enumerate(표적들)}
    장들 = {팔: 장만들기(쌍들[팔], 문맥번호, 표적번호) for 팔 in ("local", "global", "lead")}
    대체배선들 = {s: 순환배선(표적들, 지지, s) for s in 씨앗들}
    뒤섞기장들 = {s: 열뒤섞기(장들["local"], 표적들, 표적번호, 대체배선들[s]) for s in 씨앗들}
    결과: dict[str, Any] = {
        "code_version": 코드버전,
        "mode": "actual_type_smoke" if args.smoke else "one_percent_direct_scout",
        "code_sha256": 파일해시(Path(__file__)),
        "card_sha256": 파일해시(args.card),
        "database_contract": {"path": str(args.database), "bytes": args.database.stat().st_size, "mtime_ns": args.database.stat().st_mtime_ns},
        "data_audit": 자료감사,
        "trace_audit": {
            "documents_with_queries": sum(bool(d["queries"]) for d in 문서들),
            "train_query_occurrences": len(학습),
            "supported_targets": len(표적들),
            "context_words": len(문맥들),
            "matrix_shapes": {팔: list(장.shape) for 팔, 장 in 장들.items()},
            "matrix_nnz": {팔: int(장.nnz) for 팔, 장 in 장들.items()},
            "raw_pair_edges": {팔: len(쌍) for 팔, 쌍 in 쌍들.items()},
        },
        "address_audit": 주소결과,
        "backprop_used": False,
        "float_learning_used": False,
        "external_pretrained_model_used": False,
        "external_embedding_used": False,
    }
    if args.smoke:
        결과["evaluation"] = None
        결과["gates"] = {"actual_types_reached_terminal_json": all(장.dtype == np.int64 for 장 in 장들.values())}
        결과["failed_gates"] = [k for k, v in 결과["gates"].items() if not v]
        결과["verdict"] = "GLIM3_366P_ACTUAL_TYPE_SMOKE_NO_SCORE" if not 결과["failed_gates"] else "GLIM3_366P_SMOKE_INVALID"
    else:
        평가결과 = 평가(문서들, 지지, 쌍들, 장들, 뒤섞기장들, 문맥번호, 표적들, 표적번호, 대체배선들, 마감)
        결과["evaluation"] = 평가결과
        관문 = {
            "G1_sample_rate_split_address_contract": 0.008 <= 자료감사["sample_rate"] <= 0.012 and 주소결과["collisions"] == 0 and 주소결과["roundtrip_errors"] == 0,
            "G2_basic_strict_novel_rows_ge_256": 평가결과["basic_strict_novel_rows"] >= 256,
            "G3_direct_activation_ge_020": 평가결과["direct_activation_rate"] >= 0.20,
            "G4_all_seeds_main_choice_ge_020": all(s["choice_difference_by_arm"]["main"] >= 0.20 for s in 평가결과["seeds"]),
            "G5_all_seeds_main_minus_strongest_ge_005": all(s["main_minus_strongest"] >= 0.05 for s in 평가결과["seeds"]),
            "G6_all_bootstrap_lower95_gt_0": all(s["document_component_bootstrap_lower95"] > 0 for s in 평가결과["seeds"]),
            "G7_int64_observed_bound": bool(평가결과["int64_bound_observed"]),
        }
        결과["gates"] = 관문
        결과["failed_gates"] = [k for k, v in 관문.items() if not v]
        결과["verdict"] = "GLIM3_366P_MONOTONE_COMPRESSION_NOVEL_DIRECT_PASS" if not 결과["failed_gates"] else "GLIM3_366P_MONOTONE_COMPRESSION_NOVEL_DIRECT_FAIL"
    결과["elapsed_seconds"] = time.perf_counter() - 시작
    결과["peak_rss_proxy_bytes"] = 현재메모리()
    결과["claim_boundary"] = "통과해도 같은 자료원의 1% 직접판이다. 독립승격·자유생성·101환류·완성도 상승은 판정하지 않는다."
    return 결과


def 인수() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--database", type=Path, default=기본원장)
    p.add_argument("--card", type=Path, default=기본카드)
    p.add_argument("--output-dir", type=Path, default=기본출력)
    p.add_argument("--deadline-seconds", type=float, default=600.0)
    return p.parse_args()


def main() -> None:
    args = 인수()
    결과 = 실행(args)
    이름 = "glim3_366p_actual_type_smoke.json" if args.smoke else "glim3_366p_one_percent_direct_results.json"
    경로 = args.output_dir / 이름
    원자JSON(결과, 경로)
    진행("VERDICT", verdict=결과["verdict"], sample=결과["data_audit"]["sample_hashes"], elapsed=round(결과["elapsed_seconds"], 3), path=경로)
    if 결과["failed_gates"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
