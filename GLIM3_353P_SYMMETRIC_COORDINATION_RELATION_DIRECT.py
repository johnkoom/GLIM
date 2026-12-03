#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 353P: 대칭 나란히관계 C-R-C의 1% 자연 직접판.

의미값은 코퍼스의 나란히 발생쌍에서만 배운다. GLIM58은 마지막 음절의
종성칸과 exact 낱말주소를 읽는 연산매체이며 글몸 닮음을 의미로 쓰지 않는다.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from scipy import sparse

import glim_encoder as glim


코드버전 = "GLIM3_353P_SYMMETRIC_COORDINATION_RELATION_DIRECT_V1"
말뭉치기본 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
카드기본 = Path("GLIM3_353P_대칭나란히연결_1퍼센트직접판카드.md")
기준코드기본 = Path("GLIM3_334P_후보없는_전체어휘_미본관계순위.py")
주소코드기본 = Path("GLIM3_322A_FULL_SCALE_CCTC_COLAB.py")
어휘기본 = Path("_glim3_334p_local/glim3_334p_clean_vocabulary_addresses.json.gz")
인접장기본 = Path("_glim3_334p_local/glim3_334p_20m_cctc_csr.npz")
출력기본 = Path("_glim3_353p_local")

어휘폭 = 30_000
직접질의수 = 96
연기질의수 = 8
직접바이트 = 20_000_000
연기바이트 = 2_000_000
시한초 = 600.0
대조씨앗들 = (353_101, 353_102, 353_103)
붓스트랩씨앗 = 353_901
붓스트랩횟수 = 5_000


class 직접판종료(RuntimeError):
    pass


def 진행(표지: str, **값) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 덩이 in iter(lambda: 손잡이.read(16 << 20), b""):
            해시.update(덩이)
    return 해시.hexdigest()


def 원자JSON쓰기(경로: Path, 내용) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_suffix(경로.suffix + ".tmp")
    임시.write_text(json.dumps(내용, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(임시, 경로)


def 모듈읽기(경로: Path, 이름: str):
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    if 명세 is None or 명세.loader is None:
        raise ImportError(경로)
    모듈 = importlib.util.module_from_spec(명세)
    sys.modules[이름] = 모듈
    명세.loader.exec_module(모듈)
    return 모듈


def 최고RSS() -> int:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


def 종성있음_글림(낱말: str) -> bool:
    """GLIM58 마지막 음절의 종성길이 5비트만 읽는다."""
    비트 = glim.encode_syllable(낱말[-1])
    if 비트 is None or len(비트) != 58:
        raise ValueError("한글 음절이 아닌 낱말")
    종성길이시작 = glim.CHO_LEN_BITS + glim.CHO_SLOT_BITS + glim.JUNG_LEN_BITS + glim.JUNG_SLOT_BITS
    종성길이 = int(비트[종성길이시작:종성길이시작 + glim.JONG_LEN_BITS], 2)
    return 종성길이 > 0


def 종결조사벗기기(낱말: str, 어휘번호: dict[str, int], 필수: bool) -> str | None:
    """사전등록한 한 겹 조사만 GLIM 종성계약으로 벗긴다."""
    규칙 = (
        ("은", True), ("는", False),
        ("이", True), ("가", False),
        ("을", True), ("를", False),
        ("도", None),
    )
    for 조사, 필요한종성 in 규칙:
        if not 낱말.endswith(조사) or len(낱말) <= len(조사) + 1:
            continue
        바탕 = 낱말[:-len(조사)]
        if 필요한종성 is not None and 종성있음_글림(바탕) != 필요한종성:
            continue
        if 바탕 in 어휘번호:
            return 바탕
    if 필수:
        return None
    return 낱말 if 낱말 in 어휘번호 else None


def 관계발생훑기(
    말뭉치: Path,
    바이트상한: int,
    어휘번호: dict[str, int],
    기준모듈,
    시한확인,
):
    """시험문서를 뺀 완전행에서 고정 나란히꼴을 양방향으로 센다."""
    발생 = collections.Counter()
    행합 = np.zeros(어휘폭, dtype=np.int64)
    열합 = np.zeros(어휘폭, dtype=np.int64)
    본문서 = set()
    읽은바이트 = 0
    원시행 = 중복 = 시험제외 = 유효문서 = 0
    후보꼴 = 유효꼴 = 0
    꼴별 = collections.Counter()
    주소왕복오류 = 0

    def 추가(왼낱말: str | None, 오른낱말: str | None, 꼴: str):
        nonlocal 유효꼴, 주소왕복오류
        if 왼낱말 is None or 오른낱말 is None or 왼낱말 == 오른낱말:
            return
        왼 = 어휘번호.get(왼낱말, -1)
        오른 = 어휘번호.get(오른낱말, -1)
        if 왼 < 0 or 오른 < 0:
            return
        # 실제 GLIM 낱말주소를 한 번 왕복한다. 의미점수에는 쓰지 않는다.
        for 낱말 in (왼낱말, 오른낱말):
            주소 = 주소모듈.낱말주소(낱말)
            주소왕복오류 += int(주소모듈.주소복원(주소) != 낱말)
        for 출발, 도착 in ((왼, 오른), (오른, 왼)):
            열쇠 = 출발 * 어휘폭 + 도착
            발생[열쇠] += 1
            행합[출발] += 1
            열합[도착] += 1
        유효꼴 += 1
        꼴별[꼴] += 1

    with 말뭉치.open("rb") as 손잡이:
        while 읽은바이트 < 바이트상한:
            시작 = 읽은바이트
            원시 = 손잡이.readline()
            if not 원시:
                break
            끝 = 시작 + len(원시)
            if 끝 > 바이트상한:
                break
            읽은바이트 = 끝
            원시행 += 1
            if 원시행 % 20_000 == 0:
                시한확인("coordination_scan", raw_lines=원시행, bytes_read=읽은바이트)
            해석 = 기준모듈.한글낱말들과위치(원시)
            if 해석 is None:
                continue
            낱말들, _위치들 = 해석
            문서해시 = 기준모듈.정규해시(낱말들)
            if 문서해시 in 본문서:
                중복 += 1
                continue
            본문서.add(문서해시)
            if 기준모듈.시험접기(문서해시):
                시험제외 += 1
                continue
            유효문서 += 1

            # 붙임꼴: X와/과 Y. 오른쪽은 종결조사가 실제로 있어야 한다.
            for 자리 in range(len(낱말들) - 1):
                왼원형, 오른원형 = 낱말들[자리], 낱말들[자리 + 1]
                if len(왼원형) < 3 or 왼원형[-1] not in ("와", "과"):
                    continue
                후보꼴 += 1
                바탕 = 왼원형[:-1]
                표지 = 왼원형[-1]
                if len(바탕) < 2 or 바탕 not in 어휘번호:
                    continue
                if (표지 == "와") != (not 종성있음_글림(바탕)):
                    continue
                오른 = 종결조사벗기기(오른원형, 어휘번호, 필수=True)
                추가(바탕, 오른, "와과")

            # 분리꼴: X 및/또는 Y.
            for 자리 in range(1, len(낱말들) - 1):
                표지 = 낱말들[자리]
                if 표지 not in ("및", "또는"):
                    continue
                후보꼴 += 1
                왼 = 낱말들[자리 - 1]
                오른 = 종결조사벗기기(낱말들[자리 + 1], 어휘번호, 필수=False)
                추가(왼 if 왼 in 어휘번호 else None, 오른, 표지)

    return 발생, 행합, 열합, {
        "bytes_read": 읽은바이트,
        "raw_lines": 원시행,
        "duplicates_removed": 중복,
        "test_documents_excluded": 시험제외,
        "training_documents": 유효문서,
        "candidate_patterns": 후보꼴,
        "accepted_patterns": 유효꼴,
        "accepted_by_pattern": dict(꼴별),
        "directed_event_count": int(sum(발생.values())),
        "unique_directed_pairs": len(발생),
        "glim_address_roundtrip_errors": 주소왕복오류,
    }


def 대조배선들(빈도, 인접그래프, 관계csr, 씨앗들):
    """같은 빈도·인접차수·종성칸 안에서만 관계노드 정체성을 순환한다."""
    활성 = np.flatnonzero((np.diff(관계csr.indptr) + np.diff(관계csr.tocsc().indptr)) > 0)
    칸들 = collections.defaultdict(list)
    for 번호 in 활성:
        번호 = int(번호)
        낱말 = 전역낱말들[번호]
        열쇠 = (
            기준모듈전역.칸값(int(빈도[번호])),
            기준모듈전역.칸값(int(인접그래프["indegree"][번호])),
            기준모듈전역.칸값(int(인접그래프["outdegree"][번호])),
            int(종성있음_글림(낱말)),
        )
        칸들[열쇠].append(번호)
    사용가능 = np.zeros(어휘폭, dtype=bool)
    for 구성원 in 칸들.values():
        if len(구성원) >= 2:
            사용가능[구성원] = True

    # 외톨이의 간선을 주력에서도 지워 배선 공정성을 맞춘다.
    coo = 관계csr.tocoo()
    유지 = 사용가능[coo.row] & 사용가능[coo.col]
    주력 = sparse.coo_matrix(
        (coo.data[유지], (coo.row[유지], coo.col[유지])),
        shape=관계csr.shape,
        dtype=np.int64,
    ).tocsr()
    주력.sum_duplicates()
    주력.sort_indices()

    배선들 = []
    감사들 = []
    for 씨앗 in 씨앗들:
        난수 = random.Random(씨앗)
        배선 = np.arange(어휘폭, dtype=np.int32)
        for 구성원 in 칸들.values():
            if len(구성원) < 2:
                continue
            순환 = 구성원[:]
            난수.shuffle(순환)
            for 자리, 원래 in enumerate(순환):
                배선[원래] = 순환[(자리 + 1) % len(순환)]
        사용노드 = np.flatnonzero(사용가능)
        고정점 = int(np.count_nonzero(배선[사용노드] == 사용노드))
        배선들.append(배선)
        감사들.append({
            "seed": 씨앗,
            "bins": len(칸들),
            "permutable_bins": sum(len(v) >= 2 for v in 칸들.values()),
            "active_nodes_before_filter": int(len(활성)),
            "used_nodes": int(len(사용노드)),
            "used_node_fixed_points": 고정점,
        })
    return 주력, 배선들, 감사들


def 관계옮기기(관계csr, 배선):
    coo = 관계csr.tocoo()
    옮김 = sparse.coo_matrix(
        (coo.data.copy(), (배선[coo.row], 배선[coo.col])),
        shape=관계csr.shape,
        dtype=np.int64,
    ).tocsr()
    옮김.sum_duplicates()
    옮김.sort_indices()
    return 옮김


def 나란히점수(인접csr, 관계csr, 출발: int) -> np.ndarray:
    첫 = 인접csr.getrow(출발) @ 관계csr
    끝 = 첫 @ 인접csr
    if sparse.issparse(끝):
        끝 = 끝.toarray()
    점수 = np.asarray(끝, dtype=np.int64).reshape(-1)
    점수[출발] = 0
    if 점수.shape != (어휘폭,) or np.any(점수 < 0):
        raise RuntimeError("C-R-C 점수 자료계약 위반")
    return 점수


def 느린나란히점수(인접csr, 관계csr, 출발: int) -> np.ndarray:
    """희소곱과 독립인 세 겹 Python 정수참조."""
    중간 = collections.defaultdict(int)
    시작, 끝 = 인접csr.indptr[출발], 인접csr.indptr[출발 + 1]
    for u, cu in zip(인접csr.indices[시작:끝], 인접csr.data[시작:끝]):
        왼, 오른 = 관계csr.indptr[u], 관계csr.indptr[u + 1]
        for v, ruv in zip(관계csr.indices[왼:오른], 관계csr.data[왼:오른]):
            중간[int(v)] += int(cu) * int(ruv)
    점수 = np.zeros(어휘폭, dtype=np.int64)
    for v, 값 in 중간.items():
        왼, 오른 = 인접csr.indptr[v], 인접csr.indptr[v + 1]
        for t, cvt in zip(인접csr.indices[왼:오른], 인접csr.data[왼:오른]):
            점수[int(t)] += int(값) * int(cvt)
    점수[출발] = 0
    return 점수


def 상위서명(점수, 수=1_000) -> str:
    번호 = np.arange(len(점수), dtype=np.int32)
    순서 = np.lexsort((번호, -점수))[:수]
    return hashlib.sha256(np.ascontiguousarray(순서).tobytes()).hexdigest()


def 평균(값들) -> float:
    return float(sum(값들) / len(값들)) if 값들 else 0.0


def 차이붓스트랩(주력, 대조, 문서들, 씨앗, 횟수):
    묶음 = collections.defaultdict(list)
    for 번호, 문서 in enumerate(문서들):
        묶음[문서].append(번호)
    열쇠들 = sorted(묶음)
    난수 = np.random.default_rng(씨앗)
    차이 = np.asarray(주력, dtype=np.float64) - np.asarray(대조, dtype=np.float64)
    표본 = np.empty(횟수, dtype=np.float64)
    for 반복 in range(횟수):
        고른 = 난수.integers(0, len(열쇠들), size=len(열쇠들))
        번호들 = [번호 for 자리 in 고른 for 번호 in 묶음[열쇠들[int(자리)]]]
        표본[반복] = float(np.mean(차이[번호들]))
    return [float(np.quantile(표본, 0.025)), float(np.quantile(표본, 0.975))]


def 실행(args):
    시작시각 = time.perf_counter()
    출력폴더 = Path(args.output_dir)
    출력폴더.mkdir(parents=True, exist_ok=True)
    모드 = "smoke" if args.smoke else "direct"
    결과경로 = 출력폴더 / f"glim3_353p_{모드}_results.json"
    카드 = Path(args.card)
    코드해시 = 파일해시(Path(__file__))
    카드해시 = 파일해시(카드)

    def 시한확인(단계: str, **추가):
        경과 = time.perf_counter() - 시작시각
        if 경과 > 시한초:
            결과 = {
                "code_version": 코드버전,
                "verdict": "GLIM3_353P_NOT_TESTED_BUDGET",
                "stage": 단계,
                "elapsed_seconds": 경과,
                "performance_opened": False,
                **추가,
            }
            원자JSON쓰기(결과경로, 결과)
            raise 직접판종료(결과["verdict"])

    말뭉치 = Path(args.corpus)
    기준코드 = Path(args.source_334p)
    주소코드 = Path(args.source_322a)
    어휘경로 = Path(args.vocabulary)
    인접장경로 = Path(args.cctc)
    자산들 = (말뭉치, 기준코드, 주소코드, 어휘경로, 인접장경로, 카드)
    if not all(경로.is_file() for 경로 in 자산들):
        raise FileNotFoundError({str(경로): 경로.is_file() for 경로 in 자산들})

    global 기준모듈전역, 주소모듈, 전역낱말들
    기준모듈전역 = 모듈읽기(기준코드, "glim3_334p_for_353p")
    주소모듈 = 모듈읽기(주소코드, "glim3_322a_for_353p")
    with gzip.open(어휘경로, "rt", encoding="utf-8") as 손잡이:
        어휘꾸러미 = json.load(손잡이)
    전역낱말들 = list(어휘꾸러미["words"])
    어휘번호 = {낱말: 번호 for 번호, 낱말 in enumerate(전역낱말들)}
    if len(전역낱말들) != 어휘폭 or len(어휘번호) != 어휘폭:
        raise RuntimeError("동결 30,000어휘 계약 위반")
    주소충돌 = 어휘폭 - len({주소모듈.낱말주소(낱말) for 낱말 in 전역낱말들})
    주소왕복오류 = sum(
        주소모듈.주소복원(주소모듈.낱말주소(낱말)) != 낱말
        for 낱말 in 전역낱말들
    )
    if 주소충돌 or 주소왕복오류:
        raise RuntimeError("GLIM58 주소 계약 위반")

    인접csr = sparse.load_npz(인접장경로).astype(np.int64).tocsr()
    인접csr.sum_duplicates()
    인접csr.sort_indices()
    인접그래프 = 기준모듈전역.그래프정규({"csr": 인접csr})

    빈영수증 = lambda *_args, **_kwargs: None
    빈도, _문서빈도, 시험문서, 훑기감사 = 기준모듈전역.자료와시험문서훑기(
        말뭉치, 어휘번호, 시한확인, 빈영수증
    )
    쌍자료 = 기준모듈전역.완전행쌍통과(
        말뭉치, 어휘번호, 시한확인, 빈영수증
    )
    원시csr, 원시csc = 기준모듈전역.원시이웃장(쌍자료["full_pairs"])
    출발배선, 출발배선감사 = 기준모듈전역.출발뒤섞기만들기(
        빈도, 인접그래프, 334_401
    )
    질의들, 봉인정답, _자격문서, 질의발동감사 = 기준모듈전역.고정질의만들기(
        시험문서, 쌍자료["full_pairs"], 출발배선, 원시csr, 원시csc, 인접그래프
    )
    if len(질의들) != 512:
        raise RuntimeError(f"334P 질의 재현 실패: {len(질의들)}")

    바이트상한 = 연기바이트 if args.smoke else 직접바이트
    발생, 행합, 열합, 추출감사 = 관계발생훑기(
        말뭉치, 바이트상한, 어휘번호, 기준모듈전역, 시한확인
    )
    전체발생 = int(sum(발생.values()))
    관계그래프 = 주소모듈.희소그래프(
        발생, 행합, 열합, 전체발생, 어휘폭, f"GRAPH-353P-{모드}"
    )
    원관계csr = 관계그래프["csr"].astype(np.int64).tocsr()
    주력관계csr, 배선들, 배선감사 = 대조배선들(
        빈도, 인접그래프, 원관계csr, 대조씨앗들
    )
    대조관계들 = [관계옮기기(주력관계csr, 배선) for 배선 in 배선들]
    대칭오류 = int((주력관계csr != 주력관계csr.T).nnz)
    간선보존오류 = sum(
        int(대조.nnz != 주력관계csr.nnz or not np.array_equal(np.sort(대조.data), np.sort(주력관계csr.data)))
        for 대조 in 대조관계들
    )

    # 나란히 직접쌍도 미본인 질의만 남기되 점수와 정답순위는 아직 열지 않는다.
    누출없는 = []
    나란히직접누출 = 0
    원관계쌍 = set(zip(원관계csr.tocoo().row.tolist(), 원관계csr.tocoo().col.tolist()))
    for 질의 in 질의들:
        정답 = int(봉인정답[str(질의["query_id"])])
        if (int(질의["source"]), 정답) in 원관계쌍 or (정답, int(질의["source"])) in 원관계쌍:
            나란히직접누출 += 1
            continue
        누출없는.append(질의)
    누출없는.sort(key=lambda 질의: hashlib.sha256(
        f"353P|{질의['doc_hash']}|{질의['char_position']}|{질의['source']}".encode("ascii")
    ).digest())
    필요한질의 = 연기질의수 if args.smoke else 직접질의수
    선택질의 = 누출없는[:필요한질의]
    if len(선택질의) < 필요한질의:
        결과 = {
            "code_version": 코드버전,
            "code_sha256": 코드해시,
            "card_sha256": 카드해시,
            "verdict": "GLIM3_353P_NO_SCORE_LOW_STRICT_UNSEEN_YIELD",
            "performance_opened": False,
            "strict_unseen_available": len(누출없는),
            "coordination_direct_leaks_removed": 나란히직접누출,
            "elapsed_seconds": time.perf_counter() - 시작시각,
        }
        원자JSON쓰기(결과경로, 결과)
        return 결과

    점수행들 = []
    비영 = 0
    서명차이 = [0, 0, 0]
    느린검사 = 0
    느린불일치 = 0
    for 질의 in 선택질의:
        시한확인("score_activation", completed=len(점수행들))
        출발 = int(질의["source"])
        주력점수 = 나란히점수(인접csr, 주력관계csr, 출발)
        대조점수들 = [나란히점수(인접csr, 대조, 출발) for 대조 in 대조관계들]
        비영 += int(np.any(주력점수 > 0))
        주력서명 = 상위서명(주력점수)
        for 번호, 대조점수 in enumerate(대조점수들):
            서명차이[번호] += int(상위서명(대조점수) != 주력서명)
        if np.any(주력점수 > 0) and 느린검사 < 8:
            느린 = 느린나란히점수(인접csr, 주력관계csr, 출발)
            느린불일치 += int(not np.array_equal(주력점수, 느린))
            느린검사 += 1
        점수행들.append((주력점수, 대조점수들))

    사용관계노드 = int(np.count_nonzero(
        (np.diff(주력관계csr.indptr) + np.diff(주력관계csr.tocsc().indptr)) > 0
    ))
    직접입력관문 = {
        "glim_address_exact": 주소충돌 == 0 and 주소왕복오류 == 0 and 추출감사["glim_address_roundtrip_errors"] == 0,
        "test_and_raw_direct_leaks_zero": all(
            int(질의["source"]) * 어휘폭 + int(봉인정답[str(질의["query_id"])]) not in 쌍자료["full_pairs"]
            and int(봉인정답[str(질의["query_id"])]) * 어휘폭 + int(질의["source"]) not in 쌍자료["full_pairs"]
            for 질의 in 선택질의
        ),
        "pattern_events_ge_1000": 추출감사["accepted_patterns"] >= 1_000,
        "positive_edges_ge_512": int(주력관계csr.nnz) >= 512,
        "relation_nodes_ge_256": 사용관계노드 >= 256,
        "active_rows_ge_half": 비영 >= (필요한질의 // 2),
        "all_control_rank_signatures_differ_ge_80pct": all(
            값 / 필요한질의 >= 0.80 for 값 in 서명차이
        ),
        "slow_reference_exact": 느린검사 >= min(8, 비영) and 느린불일치 == 0,
        "control_fixed_points_zero": all(감사["used_node_fixed_points"] == 0 for 감사 in 배선감사),
        "edge_multiset_preserved": 간선보존오류 == 0,
        "relation_symmetric": 대칭오류 == 0,
    }
    # 연기시험은 공식 과학문턱을 1/10 자료에 억지로 적용하지 않는다. 실제
    # 자료형·끝까지의 실행계약·독립 정수참조만 확인한다.
    연기입력관문 = {
        "glim_address_exact": 직접입력관문["glim_address_exact"],
        "test_and_raw_direct_leaks_zero": 직접입력관문["test_and_raw_direct_leaks_zero"],
        "pattern_and_edges_nonzero": 추출감사["accepted_patterns"] > 0 and 주력관계csr.nnz > 0,
        "relation_nodes_nonzero": 사용관계노드 > 0,
        "at_least_one_active_row": 비영 > 0,
        "each_control_changes_at_least_one_signature": all(값 > 0 for 값 in 서명차이),
        "slow_reference_exact": 직접입력관문["slow_reference_exact"],
        "control_fixed_points_zero": 직접입력관문["control_fixed_points_zero"],
        "edge_multiset_preserved": 직접입력관문["edge_multiset_preserved"],
        "relation_symmetric": 직접입력관문["relation_symmetric"],
    }
    입력관문 = 연기입력관문 if args.smoke else 직접입력관문
    공통결과 = {
        "code_version": 코드버전,
        "code_sha256": 코드해시,
        "card_sha256": 카드해시,
        "mode": 모드,
        "configuration": {
            "corpus_bytes": 바이트상한,
            "vocabulary_width": 어휘폭,
            "query_count": 필요한질의,
            "control_seeds": list(대조씨앗들),
            "backprop_used": False,
            "float_learning_used": False,
            "glim_xnor_used_as_semantics": False,
        },
        "asset_hashes": {
            "vocabulary": 파일해시(어휘경로),
            "cctc": 파일해시(인접장경로),
            "source_334p": 파일해시(기준코드),
            "source_322a": 파일해시(주소코드),
        },
        "scan_audit": 훑기감사,
        "query_activation_audit": 질의발동감사,
        "extraction_audit": 추출감사,
        "relation_audit": {
            "raw_positive_edges": int(원관계csr.nnz),
            "used_positive_edges": int(주력관계csr.nnz),
            "used_relation_nodes": 사용관계노드,
            "symmetry_mismatches": 대칭오류,
            "control_edge_multiset_mismatches": 간선보존오류,
            "control_derangements": 배선감사,
        },
        "strict_unseen_audit": {
            "available_after_coordination_direct_pair_removal": len(누출없는),
            "coordination_direct_pairs_removed": 나란히직접누출,
            "selected_query_ids": [int(질의["query_id"]) for 질의 in 선택질의],
            "selected_document_count": len({질의["doc_hash"] for 질의 in 선택질의}),
        },
        "direct_activation": {
            "main_nonzero_rows": 비영,
            "rank_signature_differences_vs_controls": 서명차이,
            "slow_reference_checks": 느린검사,
            "slow_reference_mismatches": 느린불일치,
        },
        "input_gates": 입력관문,
        "elapsed_seconds_before_labels": time.perf_counter() - 시작시각,
        "peak_rss_bytes": 최고RSS(),
    }

    if args.smoke:
        판정 = "GLIM3_353P_ACTUAL_TYPE_SMOKE_PASS" if all(입력관문.values()) else "GLIM3_353P_ACTUAL_TYPE_SMOKE_NO_SCORE"
        결과 = 공통결과 | {
            "verdict": 판정,
            "performance_opened": False,
            "elapsed_seconds": time.perf_counter() - 시작시각,
        }
        원자JSON쓰기(결과경로, 결과)
        진행("VERDICT", verdict=판정, elapsed=round(결과["elapsed_seconds"], 3))
        진행("RESULTS", path=결과경로)
        return 결과

    연기경로 = 출력폴더 / "glim3_353p_smoke_results.json"
    연기통과 = False
    if 연기경로.is_file():
        연기 = json.loads(연기경로.read_text(encoding="utf-8"))
        연기통과 = (
            연기.get("verdict") == "GLIM3_353P_ACTUAL_TYPE_SMOKE_PASS"
            and 연기.get("code_sha256") == 코드해시
            and 연기.get("card_sha256") == 카드해시
        )
    입력관문["same_source_actual_type_smoke_passed"] = 연기통과
    if not all(입력관문.values()):
        결과 = 공통결과 | {
            "verdict": "GLIM3_353P_NO_SCORE_DIRECT",
            "performance_opened": False,
            "failed_input_gates": [열쇠 for 열쇠, 값 in 입력관문.items() if not 값],
            "input_gates": 입력관문,
            "elapsed_seconds": time.perf_counter() - 시작시각,
        }
        원자JSON쓰기(결과경로, 결과)
        진행("VERDICT", verdict=결과["verdict"], failed=결과["failed_input_gates"])
        진행("RESULTS", path=결과경로)
        return 결과

    # 여기서 처음 96개 정답점수와 순위를 연다. 나머지 416개는 읽지 않는다.
    주력AUC = []
    대조AUC = [[], [], []]
    정답양성 = 0
    문서들 = []
    for 질의, (주력점수, 대조점수들) in zip(선택질의, 점수행들):
        정답 = int(봉인정답[str(질의["query_id"])])
        우주 = 기준모듈전역.평가우주(int(질의["source"]), 원시csr, 원시csc)
        주력지표 = 기준모듈전역.한질의지표(주력점수, 정답, 우주)
        주력AUC.append(float(주력지표["auc"]))
        정답양성 += int(주력지표["target_positive"])
        for 번호, 대조점수 in enumerate(대조점수들):
            대조AUC[번호].append(float(기준모듈전역.한질의지표(대조점수, 정답, 우주)["auc"]))
        문서들.append(질의["doc_hash"])

    주력평균 = 평균(주력AUC)
    대조평균 = [평균(값들) for 값들 in 대조AUC]
    차이들 = [주력평균 - 값 for 값 in 대조평균]
    구간들 = [
        차이붓스트랩(주력AUC, 대조AUC[번호], 문서들, 붓스트랩씨앗 + 번호, 붓스트랩횟수)
        for 번호 in range(3)
    ]
    최강번호 = int(np.argmax(np.asarray(대조평균)))
    의미관문 = {
        "raw_direct_leaks_zero": bool(입력관문["test_and_raw_direct_leaks_zero"]),
        "main_auc_ge_060": 주력평균 >= 0.60,
        "main_auc_each_control_gap_ge_005": all(차이 >= 0.05 for 차이 in 차이들),
        "target_positive_ge_040": 정답양성 / 필요한질의 >= 0.40,
        "strongest_control_bootstrap_lower_gt_zero": 구간들[최강번호][0] > 0.0,
    }
    판정 = "GLIM3_353P_SYMMETRIC_COORDINATION_DIRECT_PASS" if all(의미관문.values()) else "GLIM3_353P_SYMMETRIC_COORDINATION_DIRECT_FAIL"
    결과 = 공통결과 | {
        "verdict": 판정,
        "performance_opened": True,
        "input_gates": 입력관문,
        "metrics": {
            "main_auc": 주력평균,
            "control_auc": 대조평균,
            "main_minus_controls": 차이들,
            "bootstrap_ci95_main_minus_controls": 구간들,
            "strongest_control_index": 최강번호,
            "target_positive_rate": 정답양성 / 필요한질의,
        },
        "performance_gates": 의미관문,
        "elapsed_seconds": time.perf_counter() - 시작시각,
        "peak_rss_bytes": 최고RSS(),
        "claim_boundary": [
            "20MB 해시선택 96개 엄격미본 전체어휘 미니판만 판정한다.",
            "통과해도 독립 416개, 2GB, BPC, 자유생성, packed-XNOR 우월을 증명하지 않는다.",
            "GLIM58은 조사결합과 exact 주소를 읽었고 의미값은 나란히 코퍼스 관계에서 왔다.",
        ],
    }
    원자JSON쓰기(결과경로, 결과)
    진행(
        "VERDICT", verdict=판정, main_auc=round(주력평균, 6),
        strongest_control_auc=round(max(대조평균), 6), elapsed=round(결과["elapsed_seconds"], 3),
    )
    진행("RESULTS", path=결과경로)
    return 결과


def 인수분석기():
    분석기 = argparse.ArgumentParser()
    분석기.add_argument("--corpus", default=str(말뭉치기본))
    분석기.add_argument("--card", default=str(카드기본))
    분석기.add_argument("--source-334p", default=str(기준코드기본))
    분석기.add_argument("--source-322a", default=str(주소코드기본))
    분석기.add_argument("--vocabulary", default=str(어휘기본))
    분석기.add_argument("--cctc", default=str(인접장기본))
    분석기.add_argument("--output-dir", default=str(출력기본))
    모드 = 분석기.add_mutually_exclusive_group(required=True)
    모드.add_argument("--smoke", action="store_true")
    모드.add_argument("--direct", action="store_true")
    return 분석기


def main():
    args = 인수분석기().parse_args()
    실행(args)


if __name__ == "__main__":
    main()
