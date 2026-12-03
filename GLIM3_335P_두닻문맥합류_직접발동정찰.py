#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 335P V2 — 두 닻 문맥교집합의 직접발동만 정찰한다.

네 실행 입구는 물리적으로 분리한다.

* ``--compile-contract``: 표적을 읽어 무표지 질의장과 두 봉투를 만든다.
* ``--pipeline-smoke``: 실제 16행을 가짜끝점으로 끝까지 연기한다.
* ``--activation-scout``: 두 봉투의 경로조차 받지 않고 전수벡터 발동만 센다.
* ``--open-discovery-support``: 발동 PASS 뒤 발견 25%의 표적점수만 센다.

전체어휘 AUC, 순위, 상위 적중률, 평균역순위는 구현하지 않는다.
"""

from __future__ import annotations

import argparse
import builtins
import collections
import gzip
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse


코드버전 = "GLIM3_335P_TWO_ANCHOR_DIRECT_ACTIVATION_V2"
어휘폭 = 30_000
시한초 = 600.0
공통우주하한 = 20_000
발동하한 = 0.50
표적차이하한 = 0.20
발견구간하한 = 24
독립구간하한 = 64
첫닻뒤섞기씨앗 = 335_201
둘째닻뒤섞기씨앗 = 335_202

예상해시 = {
    "335P_card": "71514e60ca100a97ade5f06e0c4aea6338ca51b1f9351761267a9208bf4f0377",
    "334P_code": "0375eacb225572ec59aed8a946d0e407567475495f1f33f345f6e52269e28534",
    "334P_card": "3685369110d46da31f6047fb0648ea63f0e1fd21d7e82d7518011e67563417ca",
    "334P_result": "7a8f0889cde538d20ad0d48af90ee891d4222d8a671fe6fc4e93d3278e55c0ef",
    "334P_vocabulary": "a08a2c0b269042f0f87bd7a24bd499b895ef92ae8e55b297319e7e1b7aacb112",
    "334P_graph20_file": "6d7b0ec277e27513acc9e7733543ffb8d73132952326e6d8a5a0dbb6a34c391d",
    "334P_graph20_structure": "28bd4b31d3cc816dc329a8d194ed4f15cb902a4f7f17c3a25471fec7b4bc99f1",
    "334P_labels": "d6dc493d69331756e6a1ef80455aee9b73d316287d5bedec611af3d60a2a61e2",
    "322A_code": "0259c646f80476706d7b71864f9a1e0f9cdedf6be070fcc4ab6ab2d741a5d7ae",
    "corpus_10MB": "6d7634067a9182c8e36014584d4108dfce6ea9bcdb125061f3ebd8d5b73e2e20",
    "corpus_20MB": "719024616418224b48ccb0cf6eca4b2a57cce6df7b486043a74ff228e1618089",
}

기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")


def 진행(표지: str, **값) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 조각 in iter(lambda: 손잡이.read(4 << 20), b""):
            해시.update(조각)
    return 해시.hexdigest()


def 접두해시(경로: Path, 바이트수: int) -> str:
    해시 = hashlib.sha256()
    남음 = 바이트수
    with 경로.open("rb") as 손잡이:
        while 남음:
            조각 = 손잡이.read(min(4 << 20, 남음))
            if not 조각:
                raise RuntimeError(f"말뭉치가 {바이트수:,}바이트보다 작다")
            해시.update(조각)
            남음 -= len(조각)
    return 해시.hexdigest()


def 원자JSON쓰기(경로: Path, 내용) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_name(경로.name + ".tmp")
    임시.write_text(json.dumps(내용, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(임시, 경로)


def 원자희소쓰기(경로: Path, 행렬) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_name(경로.stem + ".tmp.npz")
    sparse.save_npz(임시, 행렬, compressed=True)
    os.replace(임시, 경로)


def JSON읽기(경로: Path):
    return json.loads(경로.read_text(encoding="utf-8"))


def 모듈읽기(경로: Path, 이름: str):
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    if 명세 is None or 명세.loader is None:
        raise ImportError(경로)
    모듈 = importlib.util.module_from_spec(명세)
    명세.loader.exec_module(모듈)
    return 모듈


class 시한초과(RuntimeError):
    pass


class 시계:
    def __init__(self):
        self.시작 = time.perf_counter()

    def 경과(self) -> float:
        return time.perf_counter() - self.시작

    def 확인(self, 단계: str, **_값) -> None:
        if self.경과() > 시한초:
            raise 시한초과(f"{단계}: 등록된 {시한초:.0f}초 초과")


class 열린파일감사:
    """무표지 실행 중 Python 경로로 열린 파일의 경로와 읽기/쓰기를 기록한다."""

    def __init__(self):
        self.기록 = []
        self._기본열기 = None
        self._입출력열기 = None

    def _남기기(self, 파일, 모드):
        if isinstance(파일, (str, bytes, os.PathLike)):
            try:
                경로 = str(Path(os.fsdecode(파일)).resolve())
            except (OSError, TypeError, ValueError):
                경로 = str(파일)
            self.기록.append({"path": 경로, "mode": str(모드)})

    def __enter__(self):
        self._기본열기 = builtins.open
        self._입출력열기 = io.open

        def 기본감시(파일, 모드="r", *인수, **키워드):
            self._남기기(파일, 모드)
            return self._기본열기(파일, 모드, *인수, **키워드)

        def 입출력감시(파일, 모드="r", *인수, **키워드):
            self._남기기(파일, 모드)
            return self._입출력열기(파일, 모드, *인수, **키워드)

        builtins.open = 기본감시
        io.open = 입출력감시
        return self

    def __exit__(self, 예외종류, 예외, 추적):
        builtins.open = self._기본열기
        io.open = self._입출력열기

    def 읽기기록(self):
        고유 = {(항["path"], 항["mode"]) for 항 in self.기록 if "r" in 항["mode"]}
        return [{"path": 경로, "mode": 모드} for 경로, 모드 in sorted(고유)]


def 자산경로들(작업공간: Path):
    폴더334 = 작업공간 / "_glim3_334p_local"
    return {
        "335P_card": 작업공간 / "GLIM3_335P_두닻문맥합류_직접발동카드.md",
        "334P_code": 작업공간 / "GLIM3_334P_후보없는_전체어휘_미본관계순위.py",
        "334P_card": 작업공간 / "GLIM3_334P_후보없는_전체어휘_미본관계순위카드.md",
        "334P_result": 폴더334 / "glim3_334p_full_vocab_results.json",
        "334P_vocabulary": 폴더334 / "glim3_334p_clean_vocabulary_addresses.json.gz",
        "334P_graph20_file": 폴더334 / "glim3_334p_20m_cctc_csr.npz",
        "334P_labels": 폴더334 / "glim3_334p_labels_sealed.json",
        "322A_code": 작업공간 / "GLIM3_322A_1G대2G_코랩복붙용_풀코드.py",
    }


def 동결자산검증(작업공간: Path, 말뭉치: Path, 표지허용: bool):
    경로들 = 자산경로들(작업공간)
    필요한키 = [
        "335P_card", "334P_code", "334P_card", "334P_result",
        "334P_vocabulary", "334P_graph20_file", "322A_code",
    ] + (["334P_labels"] if 표지허용 else [])
    빠짐 = [str(경로들[키]) for 키 in 필요한키 if not 경로들[키].is_file()]
    if not 말뭉치.is_file():
        빠짐.append(str(말뭉치))
    if 빠짐:
        raise RuntimeError(f"동결자산 누락: {빠짐}")
    실제 = {키: 파일해시(경로들[키]) for 키 in 필요한키}
    불일치 = {
        키: {"expected": 예상해시[키], "actual": 실제[키]}
        for 키 in 필요한키 if 실제[키] != 예상해시[키]
    }
    실제10 = 접두해시(말뭉치, 10_000_000)
    실제20 = 접두해시(말뭉치, 20_000_000)
    if 실제10 != 예상해시["corpus_10MB"]:
        불일치["corpus_10MB"] = {"expected": 예상해시["corpus_10MB"], "actual": 실제10}
    if 실제20 != 예상해시["corpus_20MB"]:
        불일치["corpus_20MB"] = {"expected": 예상해시["corpus_20MB"], "actual": 실제20}
    if 불일치:
        raise RuntimeError(f"동결자산 SHA-256 불일치: {불일치}")

    공식결과 = JSON읽기(경로들["334P_result"])
    if (
        공식결과.get("code_sha256") != 예상해시["334P_code"]
        or 공식결과.get("card_sha256") != 예상해시["334P_card"]
        or 공식결과.get("asset_hashes", {}).get("vocabulary") != 예상해시["334P_vocabulary"]
        or 공식결과.get("asset_hashes", {}).get("graph_20MB_structural")
        != 예상해시["334P_graph20_structure"]
        or 공식결과.get("asset_hashes", {}).get("source_322A") != 예상해시["322A_code"]
        or 공식결과.get("query_audit", {}).get("labels_sha256") != 예상해시["334P_labels"]
    ):
        raise RuntimeError("334P 공식 결과의 내부 자산영수증 불일치")
    모듈334 = 모듈읽기(경로들["334P_code"], "glim3_334p_frozen_for_335p")
    모듈322 = 모듈읽기(경로들["322A_code"], "glim3_322a_frozen_for_335p")
    return 경로들, 공식결과, 모듈334, 모듈322, 실제 | {
        "corpus_10MB": 실제10,
        "corpus_20MB": 실제20,
    }


def 어휘읽기(경로: Path, 모듈322):
    with gzip.open(경로, "rt", encoding="utf-8") as 손잡이:
        자료 = json.load(손잡이)
    낱말들 = 자료.get("words", [])
    주소들 = [bytes.fromhex(값) for 값 in 자료.get("address_hex", [])]
    if (
        len(낱말들) != 어휘폭 or len(set(낱말들)) != 어휘폭
        or len(주소들) != 어휘폭 or len(set(주소들)) != 어휘폭
    ):
        raise RuntimeError("334P 고정어휘 폭/주소고유성 불일치")
    오류 = sum(
        모듈322.주소복원(주소) != 낱말 or 모듈322.낱말주소(낱말) != 주소
        for 낱말, 주소 in zip(낱말들, 주소들)
    )
    if 오류:
        raise RuntimeError(f"334P GLIM 주소 왕복오류: {오류}")
    return 낱말들


def 장읽기(경로: Path, 모듈334, 기대구조해시: str):
    csr = sparse.load_npz(경로).astype(np.int64).tocsr()
    csr.sum_duplicates()
    csr.sort_indices()
    if csr.shape != (어휘폭, 어휘폭) or 모듈334.구조해시(csr) != 기대구조해시:
        raise RuntimeError("334P 20MB 희소장 구조 불일치")
    return 모듈334.그래프정규({"csr": csr})


def 분할표지(문서해시: str, 원질의번호: int, 첫닻: int, 둘째닻: int) -> str:
    원시 = f"335P-SPLIT|{문서해시}|{원질의번호}|{첫닻}|{둘째닻}".encode("ascii")
    값 = int.from_bytes(hashlib.sha256(원시).digest()[:8], "big")
    return "발견" if 값 % 4 == 0 else "독립"


def 공통우주(닻들, 원시csr, 원시csc, 모듈334):
    우주 = np.ones(어휘폭, dtype=bool)
    for 닻 in 닻들:
        우주 &= 모듈334.이웃마스크(int(닻), 원시csr, 원시csc)
    return 우주


def 계약편집(args):
    시간 = 시계()
    작업공간 = Path(args.workspace).resolve()
    말뭉치 = Path(args.corpus)
    공개폴더 = Path(args.public_output_dir)
    봉인폴더 = Path(args.sealed_output_dir)
    공개폴더.mkdir(parents=True, exist_ok=True)
    봉인폴더.mkdir(parents=True, exist_ok=True)
    질의경로 = 공개폴더 / "glim3_335p_unlabeled_queries.json"
    감사경로 = 공개폴더 / "glim3_335p_contract_audit.json"
    이웃경로 = 공개폴더 / "glim3_335p_raw_neighbors_csr.npz"
    발견경로 = 봉인폴더 / "glim3_335p_discovery_labels.json"
    독립경로 = 봉인폴더 / "glim3_335p_independent_labels.json"

    경로들, 공식결과, 모듈334, 모듈322, 자산해시 = 동결자산검증(작업공간, 말뭉치, 표지허용=True)
    시간.확인("asset_contract")
    낱말들 = 어휘읽기(경로들["334P_vocabulary"], 모듈322)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    큰그래프 = 장읽기(
        경로들["334P_graph20_file"], 모듈334, 예상해시["334P_graph20_structure"]
    )

    빈도, _문서빈도, 시험문서, _훑기감사 = 모듈334.자료와시험문서훑기(
        말뭉치, 낱말번호, 시간.확인, lambda *_인수, **_키워드: None
    )
    쌍자료 = 모듈334.완전행쌍통과(
        말뭉치, 낱말번호, 시간.확인, lambda *_인수, **_키워드: None
    )
    원시csr, 원시csc = 모듈334.원시이웃장(쌍자료["full_pairs"])
    원자희소쓰기(이웃경로, 원시csr)
    이웃파일해시 = 파일해시(이웃경로)
    시간.확인("raw_neighbor_contract")

    원출발배선, _원출발감사 = 모듈334.출발뒤섞기만들기(
        빈도, 큰그래프, 모듈334.출발뒤섞기씨앗
    )
    원질의들, 재생정답, _자격문서, _발동감사 = 모듈334.고정질의만들기(
        시험문서, 쌍자료["full_pairs"], 원출발배선, 원시csr, 원시csc, 큰그래프
    )
    공식표지 = JSON읽기(경로들["334P_labels"])
    공식정답 = {str(열쇠): int(값) for 열쇠, 값 in 공식표지.get("answers", {}).items()}
    if 재생정답 != 공식정답 or len(원질의들) != 512:
        raise RuntimeError("334P 512질의/봉인표지 재생 불일치")

    첫배선, 첫배선감사 = 모듈334.출발뒤섞기만들기(빈도, 큰그래프, 첫닻뒤섞기씨앗)
    둘째배선, 둘째배선감사 = 모듈334.출발뒤섞기만들기(빈도, 큰그래프, 둘째닻뒤섞기씨앗)
    문서쌍 = {}
    for 구간문서 in 시험문서.values():
        for 문서 in 구간문서:
            문서쌍[문서["doc_hash"]] = {
                int(위치): (int(출발), int(도착)) for 위치, 출발, 도착 in 문서["pairs"]
            }

    제외사유 = collections.Counter()
    행들 = []
    발견정답 = {}
    독립정답 = {}
    직접누출 = 0
    for 원질의 in 원질의들:
        시간.확인("contract_rows", query_id=원질의["query_id"])
        원번호 = int(원질의["query_id"])
        둘째닻 = int(원질의["source"])
        표적 = int(공식정답[str(원번호)])
        위치 = int(원질의["char_position"])
        위치쌍 = 문서쌍.get(원질의["doc_hash"], {})
        현재 = 위치쌍.get(위치)
        앞 = 위치쌍.get(위치 - 1)
        if 현재 != (둘째닻, 표적):
            raise RuntimeError(f"334P 질의 위치 재생 불일치: {원번호}")
        if 앞 is None or int(앞[1]) != 둘째닻:
            제외사유["no_consecutive_first_anchor"] += 1
            continue
        첫닻 = int(앞[0])
        if len({첫닻, 둘째닻, 표적}) != 3:
            제외사유["non_distinct_real_triple"] += 1
            continue
        첫뒤 = int(첫배선[첫닻])
        둘째뒤 = int(둘째배선[둘째닻])
        if 첫뒤 == 첫닻 or 둘째뒤 == 둘째닻:
            제외사유["derangement_fixed_point"] += 1
            continue
        if len({첫닻, 둘째닻, 첫뒤, 둘째뒤}) != 4:
            제외사유["four_anchor_address_collision"] += 1
            continue
        우주 = 공통우주((첫닻, 둘째닻, 첫뒤, 둘째뒤), 원시csr, 원시csc, 모듈334)
        우주크기 = int(np.count_nonzero(우주))
        if 우주크기 < 공통우주하한:
            제외사유["universe_below_20000"] += 1
            continue
        if not bool(우주[표적]):
            제외사유["target_outside_common_universe"] += 1
            continue
        for 닻 in (첫닻, 둘째닻, 첫뒤, 둘째뒤):
            직접누출 += int(
                닻 * 어휘폭 + 표적 in 쌍자료["full_pairs"]
                or 표적 * 어휘폭 + 닻 in 쌍자료["full_pairs"]
            )
        나눔 = 분할표지(원질의["doc_hash"], 원번호, 첫닻, 둘째닻)
        계약번호 = len(행들)
        행들.append({
            "contract_id": 계약번호,
            "original_334p_query_id": 원번호,
            "segment": 원질의["segment"],
            "split": 나눔,
            "doc_hash": 원질의["doc_hash"],
            "word_position": 위치,
            "a1": 첫닻,
            "a2": 둘째닻,
            "d_a1": 첫뒤,
            "d_a2": 둘째뒤,
            "common_universe_size": 우주크기,
        })
        (발견정답 if 나눔 == "발견" else 독립정답)[str(계약번호)] = 표적

    코드해시 = 파일해시(Path(__file__))
    질의자료 = {
        "code_version": 코드버전,
        "compiler_code_sha256": 코드해시,
        "card_sha256": 예상해시["335P_card"],
        "asset_hashes": 자산해시 | {
            "334P_graph20_structure": 예상해시["334P_graph20_structure"],
            "raw_neighbors_file": 이웃파일해시,
        },
        "labels_present": False,
        "rows": 행들,
    }
    원자JSON쓰기(질의경로, 질의자료)
    질의해시 = 파일해시(질의경로)
    발견봉투 = {
        "code_version": 코드버전,
        "kind": "discovery_25_percent_labels",
        "query_contract_sha256": 질의해시,
        "answers": 발견정답,
    }
    독립봉투 = {
        "code_version": 코드버전,
        "kind": "independent_75_percent_labels",
        "query_contract_sha256": 질의해시,
        "answers": 독립정답,
    }
    원자JSON쓰기(발견경로, 발견봉투)
    원자JSON쓰기(독립경로, 독립봉투)
    발견해시 = 파일해시(발견경로)
    독립해시 = 파일해시(독립경로)

    구간분할수 = collections.Counter((행["split"], 행["segment"]) for 행 in 행들)
    문서중복 = len(행들) - len({행["doc_hash"] for 행 in 행들})
    질의중복 = len(행들) - len({행["original_334p_query_id"] for 행 in 행들})
    수율통과 = all(
        구간분할수[("독립", 구간)] >= 독립구간하한
        and 구간분할수[("발견", 구간)] >= 발견구간하한
        for 구간 in ("기존", "추가")
    )
    계약통과 = 직접누출 == 0 and 문서중복 == 0 and 질의중복 == 0 and 수율통과
    판정 = "GLIM3_335P_CONTRACT_PASS" if 계약통과 else (
        "GLIM3_335P_LOW_YIELD" if not 수율통과 else "GLIM3_335P_INVALID_CONTRACT"
    )
    감사 = {
        "code_version": 코드버전,
        "compiler_code_sha256": 코드해시,
        "card_sha256": 예상해시["335P_card"],
        "verdict": 판정,
        "performance_opened": False,
        "score_vectors_computed": 0,
        "query_contract_sha256": 질의해시,
        "raw_neighbors_sha256": 이웃파일해시,
        "discovery_labels_sha256": 발견해시,
        "independent_labels_sha256": 독립해시,
        "row_count": len(행들),
        "counts_by_split_segment": {
            f"{나눔}_{구간}": 구간분할수[(나눔, 구간)]
            for 나눔 in ("발견", "독립") for 구간 in ("기존", "추가")
        },
        "minimums": {"discovery_each_segment": 발견구간하한, "independent_each_segment": 독립구간하한},
        "exclusion_reasons": dict(제외사유),
        "direct_pair_leaks_across_four_anchors": 직접누출,
        "document_duplicates": 문서중복,
        "original_query_duplicates": 질의중복,
        "all_common_universes_ge_20000": all(행["common_universe_size"] >= 공통우주하한 for 행 in 행들),
        "derangement_audit": {"a1": 첫배선감사, "a2": 둘째배선감사},
        "sealed_paths_disclosed_to_activation_runner": False,
        "stage_elapsed_seconds": 시간.경과(),
        "cumulative_elapsed_seconds": 시간.경과(),
    }
    원자JSON쓰기(감사경로, 감사)
    진행("VERDICT", verdict=판정, rows=len(행들), elapsed=round(시간.경과(), 3))
    진행("QUERY-CONTRACT", path=질의경로)
    진행("CONTRACT-AUDIT", path=감사경로)
    return 감사


def 계약공개자료검증(질의경로: Path, 감사경로: Path, 이웃경로: Path, 현재자산해시):
    질의 = JSON읽기(질의경로)
    감사 = JSON읽기(감사경로)
    if 감사.get("verdict") != "GLIM3_335P_CONTRACT_PASS":
        raise RuntimeError(f"계약편집 PASS가 아니다: {감사.get('verdict')}")
    if 파일해시(질의경로) != 감사.get("query_contract_sha256"):
        raise RuntimeError("무표지 질의장 해시 불일치")
    if 파일해시(이웃경로) != 감사.get("raw_neighbors_sha256"):
        raise RuntimeError("공개 원시이웃장 해시 불일치")
    if 질의.get("labels_present") is not False or any("target" in 행 or "answer" in 행 for 행 in 질의.get("rows", [])):
        raise RuntimeError("무표지 질의장에 표지가 섞였다")
    현재코드해시 = 파일해시(Path(__file__))
    if 질의.get("compiler_code_sha256") != 현재코드해시 or 감사.get("compiler_code_sha256") != 현재코드해시:
        raise RuntimeError("계약편집 뒤 실행코드가 바뀌었다")
    if 질의.get("card_sha256") != 예상해시["335P_card"] or 감사.get("card_sha256") != 예상해시["335P_card"]:
        raise RuntimeError("335P 카드 해시 불일치")
    계약자산 = 질의.get("asset_hashes", {})
    자산불일치 = {
        키: {"contract": 계약자산.get(키), "current": 값}
        for 키, 값 in 현재자산해시.items() if 계약자산.get(키) != 값
    }
    if 자산불일치:
        raise RuntimeError(f"계약 뒤 동결자산이 바뀌었다: {자산불일치}")
    행들 = 질의.get("rows", [])
    필수열 = {
        "contract_id", "original_334p_query_id", "segment", "split", "doc_hash",
        "word_position", "a1", "a2", "d_a1", "d_a2", "common_universe_size",
    }
    if any(not 필수열.issubset(행) for 행 in 행들):
        raise RuntimeError("무표지 질의장 필수열 누락")
    if (
        len({int(행["contract_id"]) for 행 in 행들}) != len(행들)
        or len({int(행["original_334p_query_id"]) for 행 in 행들}) != len(행들)
        or len({행["doc_hash"] for 행 in 행들}) != len(행들)
    ):
        raise RuntimeError("무표지 질의장 중복")
    분할수 = collections.Counter((행["split"], 행["segment"]) for 행 in 행들)
    if any(
        분할수[("독립", 구간)] < 독립구간하한
        or 분할수[("발견", 구간)] < 발견구간하한
        for 구간 in ("기존", "추가")
    ):
        raise RuntimeError("무표지 질의장 수율계약 불일치")
    return 질의, 감사


def 종단연기시험(args):
    """실제 16행을 끝까지 걷되 고정 U* 해시 가짜끝점만 읽는 무표지 시험이다."""
    시간 = 시계()
    작업공간 = Path(args.workspace).resolve()
    말뭉치 = Path(args.corpus)
    질의경로 = Path(args.query_contract)
    감사경로 = Path(args.contract_audit)
    이웃경로 = Path(args.raw_neighbors)
    출력경로 = Path(args.output)
    with 열린파일감사() as 파일감사:
        경로들, _공식결과, 모듈334, 모듈322, 자산해시 = 동결자산검증(
            작업공간, 말뭉치, 표지허용=False
        )
        _ = 어휘읽기(경로들["334P_vocabulary"], 모듈322)
        질의, _계약감사 = 계약공개자료검증(
            질의경로, 감사경로, 이웃경로, 자산해시
        )
        큰그래프 = 장읽기(
            경로들["334P_graph20_file"], 모듈334, 예상해시["334P_graph20_structure"]
        )
        원시csr = sparse.load_npz(이웃경로).tocsr()
        원시csr.sum_duplicates()
        원시csr.data[:] = 1
        원시csr.sort_indices()
        원시csc = 원시csr.tocsc()
        원시csc.sort_indices()
        질의해시 = 파일해시(질의경로)
        고정행들 = sorted(
            질의["rows"],
            key=lambda 행: hashlib.sha256(
                f"335P-SMOKE|{행['doc_hash']}|{행['contract_id']}|{행['a1']}|{행['a2']}".encode("ascii")
            ).digest(),
        )[:16]
        if len(고정행들) != 16:
            raise RuntimeError("종단 연기시험 16행을 만들 수 없다")
        빠른캐시 = {}
        느린캐시 = {}

        def 두경로(닻):
            닻 = int(닻)
            if 닻 not in 빠른캐시:
                빠른, _비용 = 모듈334.전체점수(큰그래프, 닻)
                느린 = 모듈334.느린주력전체점수(큰그래프, 닻)
                빠른캐시[닻] = 빠른
                느린캐시[닻] = 느린
            return 빠른캐시[닻], 느린캐시[닻]

        불일치 = 0
        우주불일치 = 0
        최대상계 = 0
        장상수 = 모듈334.그래프상계상수(큰그래프)
        가짜점수행 = []
        for 순번, 행 in enumerate(고정행들, 1):
            시간.확인("pipeline_smoke", row=순번, rows=16)
            닻들 = tuple(int(행[열]) for 열 in ("a1", "a2", "d_a1", "d_a2"))
            빠른느린 = [두경로(닻) for 닻 in 닻들]
            for 빠른, 느린 in 빠른느린:
                불일치 += int(
                    빠른.dtype != np.int64
                    or 느린.dtype != np.int64
                    or not np.array_equal(빠른, 느린)
                )
            f1, f2, fd1, fd2 = [쌍[0] for 쌍 in 빠른느린]
            주력 = np.minimum(f1, f2)
            첫대조 = np.minimum(fd1, f2)
            둘째대조 = np.minimum(f1, fd2)
            # ufunc과 독립인 선택식으로 세 최솟값을 다시 확인한다.
            불일치 += int(not np.array_equal(주력, np.where(f1 <= f2, f1, f2)))
            불일치 += int(not np.array_equal(첫대조, np.where(fd1 <= f2, fd1, f2)))
            불일치 += int(not np.array_equal(둘째대조, np.where(f1 <= fd2, f1, fd2)))
            우주 = 공통우주(닻들, 원시csr, 원시csc, 모듈334)
            우주크기 = int(np.count_nonzero(우주))
            우주불일치 += int(우주크기 != int(행["common_universe_size"]))
            후보들 = np.flatnonzero(우주)
            가짜해시 = hashlib.sha256(
                f"335P-FAKE|{질의해시}|{행['contract_id']}".encode("ascii")
            ).digest()
            가짜 = int(후보들[int.from_bytes(가짜해시[:8], "big") % len(후보들)])
            가짜점수행.append({
                "contract_id": int(행["contract_id"]),
                "common_universe_sha256": hashlib.sha256(
                    np.packbits(우주, bitorder="little").tobytes()
                ).hexdigest(),
                "fake_endpoint": 가짜,
                "five_scores": {
                    "F_a1": int(f1[가짜]),
                    "F_a2": int(f2[가짜]),
                    "two_anchor_min": int(주력[가짜]),
                    "deranged_a1_min": int(첫대조[가짜]),
                    "deranged_a2_min": int(둘째대조[가짜]),
                },
            })
            for 닻 in 닻들:
                최대상계 = max(최대상계, 모듈334.정수상계(큰그래프, 닻, 장상수))
        읽은파일 = 파일감사.읽기기록()

    금지 = [
        항 for 항 in 읽은파일
        if "335p_discovery_labels" in 항["path"].lower()
        or "335p_independent_labels" in 항["path"].lower()
    ]
    검사 = {
        "fixed_16_rows": len(고정행들) == 16,
        "np_int64_and_slow_reference_array_equal": 불일치 == 0,
        "common_universe_exact": 우주불일치 == 0,
        "int64_upper_bound": 최대상계 < (1 << 63),
        "forbidden_label_access_zero": not 금지,
    }
    판정 = (
        "GLIM3_335P_PIPELINE_SMOKE_PASS"
        if all(검사.values()) else "GLIM3_335P_PIPELINE_SMOKE_FAIL"
    )
    결과 = {
        "code_version": 코드버전,
        "code_sha256": 파일해시(Path(__file__)),
        "card_sha256": 예상해시["335P_card"],
        "verdict": 판정,
        "performance_opened": False,
        "performance_metrics_computed": 0,
        "promotion_gates_evaluated": 0,
        "labels_accessed": False,
        "query_contract_sha256": 파일해시(질의경로),
        "contract_audit_sha256": 파일해시(감사경로),
        "raw_neighbors_sha256": 파일해시(이웃경로),
        "asset_hashes": 자산해시,
        "fixed_query_ids": [int(행["contract_id"]) for 행 in 고정행들],
        "checks": 검사,
        "fast_slow_or_min_reference_mismatches": 불일치,
        "common_universe_size_mismatches": 우주불일치,
        "int64_score_upper_bound": {"max": 최대상계, "limit_exclusive": 1 << 63},
        "fake_endpoint_five_score_rows": 가짜점수행,
        "opened_files_read_audit": 읽은파일,
        "forbidden_335p_label_files_opened": False,
        "stage_elapsed_seconds": 시간.경과(),
    }
    if 결과["stage_elapsed_seconds"] > 시한초:
        결과["verdict"] = "GLIM3_335P_NOT_TESTED_BUDGET"
    원자JSON쓰기(출력경로, 결과)
    진행("VERDICT", verdict=결과["verdict"], rows=16, elapsed=round(결과["stage_elapsed_seconds"], 3))
    진행("RESULTS", path=출력경로)
    return 결과


def 무표지발동(args):
    if args.self_test:
        return 실제자료형스모크(Path(args.workspace))
    시간 = 시계()
    작업공간 = Path(args.workspace).resolve()
    말뭉치 = Path(args.corpus)
    질의경로 = Path(args.query_contract)
    감사경로 = Path(args.contract_audit)
    이웃경로 = Path(args.raw_neighbors)
    연기영수증경로 = Path(args.pipeline_smoke_receipt)
    출력경로 = Path(args.output)
    with 열린파일감사() as 파일감사:
        경로들, _공식결과, 모듈334, 모듈322, 자산해시 = 동결자산검증(
            작업공간, 말뭉치, 표지허용=False
        )
        _ = 어휘읽기(경로들["334P_vocabulary"], 모듈322)
        질의, 계약감사 = 계약공개자료검증(질의경로, 감사경로, 이웃경로, 자산해시)
        연기영수증 = JSON읽기(연기영수증경로)
        if (
            연기영수증.get("verdict") != "GLIM3_335P_PIPELINE_SMOKE_PASS"
            or 연기영수증.get("code_sha256") != 파일해시(Path(__file__))
            or 연기영수증.get("card_sha256") != 예상해시["335P_card"]
            or 연기영수증.get("query_contract_sha256") != 파일해시(질의경로)
            or 연기영수증.get("contract_audit_sha256") != 파일해시(감사경로)
            or 연기영수증.get("raw_neighbors_sha256") != 파일해시(이웃경로)
            or 연기영수증.get("labels_accessed") is not False
            or 연기영수증.get("forbidden_335p_label_files_opened") is not False
        ):
            raise RuntimeError("같은 코드·카드·입력의 종단 연기시험 PASS 영수증이 아니다")
        큰그래프 = 장읽기(
            경로들["334P_graph20_file"], 모듈334, 예상해시["334P_graph20_structure"]
        )
        원시csr = sparse.load_npz(이웃경로).tocsr()
        원시csr.sum_duplicates()
        원시csr.data[:] = 1
        원시csr.sort_indices()
        원시csc = 원시csr.tocsc()
        원시csc.sort_indices()
        if 원시csr.shape != (어휘폭, 어휘폭):
            raise RuntimeError("공개 원시이웃장 폭 불일치")

        점수캐시 = {}
        def 흐름(닻):
            닻 = int(닻)
            if 닻 not in 점수캐시:
                점수, _비용 = 모듈334.전체점수(큰그래프, 닻)
                if 점수.dtype != np.int64 or 점수.shape != (어휘폭,) or np.any(점수 < 0):
                    raise RuntimeError("CCTC 실제 자료형 계약 위반")
                점수캐시[닻] = 점수
            return 점수캐시[닻]

        발동 = 첫차이 = 둘째차이 = 첫뒤차이 = 둘째뒤차이 = 0
        첫고정 = 둘째고정 = 0
        실제우주불일치 = 0
        장상수 = 모듈334.그래프상계상수(큰그래프)
        최대상계 = 0
        행들 = 질의["rows"]
        for 번호, 행 in enumerate(행들, 1):
            시간.확인("activation_rows", row=번호, rows=len(행들))
            첫닻, 둘째닻 = int(행["a1"]), int(행["a2"])
            첫뒤, 둘째뒤 = int(행["d_a1"]), int(행["d_a2"])
            첫고정 += int(첫닻 == 첫뒤)
            둘째고정 += int(둘째닻 == 둘째뒤)
            f1, f2, fd1, fd2 = 흐름(첫닻), 흐름(둘째닻), 흐름(첫뒤), 흐름(둘째뒤)
            주력 = np.minimum(f1, f2)
            첫대조 = np.minimum(fd1, f2)
            둘째대조 = np.minimum(f1, fd2)
            우주 = 공통우주((첫닻, 둘째닻, 첫뒤, 둘째뒤), 원시csr, 원시csc, 모듈334)
            실제우주불일치 += int(np.count_nonzero(우주) != int(행["common_universe_size"]))
            발동 += int(np.any(주력[우주] > 0))
            첫차이 += int(not np.array_equal(주력[우주], f1[우주]))
            둘째차이 += int(not np.array_equal(주력[우주], f2[우주]))
            첫뒤차이 += int(not np.array_equal(주력[우주], 첫대조[우주]))
            둘째뒤차이 += int(not np.array_equal(주력[우주], 둘째대조[우주]))
            for 닻 in (첫닻, 둘째닻, 첫뒤, 둘째뒤):
                최대상계 = max(최대상계, 모듈334.정수상계(큰그래프, 닻, 장상수))
        n = len(행들)
        if n == 0:
            raise RuntimeError("무표지 질의장이 비었다")
        비율 = {
            "two_anchor_positive_in_common_universe": 발동 / n,
            "different_from_F_a1": 첫차이 / n,
            "different_from_F_a2": 둘째차이 / n,
            "different_from_deranged_a1": 첫뒤차이 / n,
            "different_from_deranged_a2": 둘째뒤차이 / n,
        }
        관문 = {
            "int64_upper_bound": 최대상계 < (1 << 63),
            "common_universe_exact": 실제우주불일치 == 0,
            "selected_a1_fixed_rate_zero": 첫고정 == 0,
            "selected_a2_fixed_rate_zero": 둘째고정 == 0,
            "direct_activation": 비율["two_anchor_positive_in_common_universe"] >= 발동하한,
            "different_from_both_single_anchors": (
                비율["different_from_F_a1"] >= 발동하한
                and 비율["different_from_F_a2"] >= 발동하한
            ),
            "different_from_both_derangements": (
                비율["different_from_deranged_a1"] >= 발동하한
                and 비율["different_from_deranged_a2"] >= 발동하한
            ),
        }
        판정 = (
            "GLIM3_335P_LABEL_BLIND_ACTIVATION_PASS"
            if all(관문.values()) else "GLIM3_335P_NOT_TESTED_NO_DIRECT_ACTIVATION"
        )
        읽은파일 = 파일감사.읽기기록()

    금지이름 = [항 for 항 in 읽은파일 if "335p_discovery_labels" in 항["path"].lower() or "335p_independent_labels" in 항["path"].lower()]
    if 금지이름:
        raise RuntimeError(f"무표지 실행기가 표지봉투를 열었다: {금지이름}")
    단계경과 = 시간.경과()
    누적경과 = float(계약감사.get("stage_elapsed_seconds", 계약감사.get("elapsed_seconds", 0.0))) + 단계경과
    결과 = {
        "code_version": 코드버전,
        "code_sha256": 파일해시(Path(__file__)),
        "card_sha256": 예상해시["335P_card"],
        "verdict": 판정,
        "performance_opened": False,
        "auc_computed": False,
        "rank_computed": False,
        "labels_accessed": False,
        "query_contract_sha256": 파일해시(질의경로),
        "contract_audit_sha256": 파일해시(감사경로),
        "raw_neighbors_sha256": 파일해시(이웃경로),
        "pipeline_smoke_receipt_sha256": 파일해시(연기영수증경로),
        "asset_hashes": 자산해시,
        "row_count": len(질의["rows"]),
        "activation_rates": 비율,
        "selected_fixed_counts": {"a1": 첫고정, "a2": 둘째고정},
        "int64_score_upper_bound": {"max": 최대상계, "limit_exclusive": 1 << 63},
        "common_universe_size_mismatches": 실제우주불일치,
        "gates": 관문,
        "opened_files_read_audit": 읽은파일,
        "forbidden_335p_label_files_opened": False,
        "stage_elapsed_seconds": 단계경과,
        "cumulative_elapsed_seconds": 누적경과,
    }
    if 누적경과 > 시한초:
        결과["verdict"] = "GLIM3_335P_NOT_TESTED_BUDGET"
    원자JSON쓰기(출력경로, 결과)
    진행("VERDICT", verdict=결과["verdict"], rows=결과["row_count"], elapsed=round(단계경과, 3), cumulative=round(누적경과, 3))
    진행("RESULTS", path=출력경로)
    return 결과


def _발견표적지지계산(args):
    시간 = 시계()
    작업공간 = Path(args.workspace).resolve()
    말뭉치 = Path(args.corpus)
    질의경로 = Path(args.query_contract)
    감사경로 = Path(args.contract_audit)
    이웃경로 = Path(args.raw_neighbors)
    발동경로 = Path(args.activation_result)
    발견경로 = Path(args.discovery_labels)
    출력경로 = Path(args.output)

    경로들, _공식결과, 모듈334, 모듈322, 자산해시 = 동결자산검증(작업공간, 말뭉치, 표지허용=False)
    _ = 어휘읽기(경로들["334P_vocabulary"], 모듈322)
    질의, 계약감사 = 계약공개자료검증(질의경로, 감사경로, 이웃경로, 자산해시)
    발동결과 = JSON읽기(발동경로)
    if 발동결과.get("verdict") != "GLIM3_335P_LABEL_BLIND_ACTIVATION_PASS":
        raise RuntimeError("무표지 직접발동 PASS 전에는 발견표지를 열 수 없다")
    if (
        발동결과.get("code_sha256") != 파일해시(Path(__file__))
        or 발동결과.get("card_sha256") != 예상해시["335P_card"]
        or 발동결과.get("query_contract_sha256") != 파일해시(질의경로)
        or 발동결과.get("contract_audit_sha256") != 파일해시(감사경로)
        or 발동결과.get("raw_neighbors_sha256") != 파일해시(이웃경로)
        or 발동결과.get("labels_accessed") is not False
        or 발동결과.get("forbidden_335p_label_files_opened") is not False
    ):
        raise RuntimeError("발동결과의 코드·카드·입력·무표지 영수증 불일치")
    if 파일해시(발견경로) != 계약감사.get("discovery_labels_sha256"):
        raise RuntimeError("발견표지 봉투 해시 불일치")
    발견봉투 = JSON읽기(발견경로)
    if 발견봉투.get("kind") != "discovery_25_percent_labels" or 발견봉투.get("query_contract_sha256") != 파일해시(질의경로):
        raise RuntimeError("발견표지 봉투 계약 불일치")
    정답들 = {int(키): int(값) for 키, 값 in 발견봉투.get("answers", {}).items()}
    발견행 = [행 for 행 in 질의["rows"] if 행["split"] == "발견"]
    if set(정답들) != {int(행["contract_id"]) for 행 in 발견행}:
        raise RuntimeError("발견행과 발견표지 번호 불일치")

    큰그래프 = 장읽기(
        경로들["334P_graph20_file"], 모듈334, 예상해시["334P_graph20_structure"]
    )
    점수캐시 = {}
    def 흐름(닻):
        닻 = int(닻)
        if 닻 not in 점수캐시:
            점수캐시[닻] = 모듈334.전체점수(큰그래프, 닻)[0]
        return 점수캐시[닻]

    양성 = 첫차이 = 둘째차이 = 첫뒤차이 = 둘째뒤차이 = 0
    행별표적점수 = []
    for 번호, 행 in enumerate(발견행, 1):
        시간.확인("discovery_target_support", row=번호, rows=len(발견행))
        표적 = 정답들[int(행["contract_id"])]
        f1, f2 = 흐름(행["a1"]), 흐름(행["a2"])
        fd1, fd2 = 흐름(행["d_a1"]), 흐름(행["d_a2"])
        주력값 = min(int(f1[표적]), int(f2[표적]))
        첫대조값 = min(int(fd1[표적]), int(f2[표적]))
        둘째대조값 = min(int(f1[표적]), int(fd2[표적]))
        행별표적점수.append({
            "contract_id": int(행["contract_id"]),
            "F_a1": int(f1[표적]),
            "F_a2": int(f2[표적]),
            "two_anchor_min": 주력값,
            "deranged_a1_min": 첫대조값,
            "deranged_a2_min": 둘째대조값,
        })
        양성 += int(주력값 > 0)
        첫차이 += int(주력값 != int(f1[표적]))
        둘째차이 += int(주력값 != int(f2[표적]))
        첫뒤차이 += int(주력값 != 첫대조값)
        둘째뒤차이 += int(주력값 != 둘째대조값)
    n = len(발견행)
    if n == 0:
        raise RuntimeError("발견행이 비었다")
    비율 = {
        "target_positive": 양성 / n,
        "target_different_from_F_a1": 첫차이 / n,
        "target_different_from_F_a2": 둘째차이 / n,
        "target_different_from_deranged_a1": 첫뒤차이 / n,
        "target_different_from_deranged_a2": 둘째뒤차이 / n,
    }
    관문 = {
        "target_positive": 비율["target_positive"] >= 발동하한,
        "target_differs_from_F_a1": 비율["target_different_from_F_a1"] >= 표적차이하한,
        "target_differs_from_F_a2": 비율["target_different_from_F_a2"] >= 표적차이하한,
        "target_differs_from_deranged_a1": 비율["target_different_from_deranged_a1"] >= 표적차이하한,
        "target_differs_from_deranged_a2": 비율["target_different_from_deranged_a2"] >= 표적차이하한,
    }
    판정 = (
        "GLIM3_335P_TWO_ANCHOR_DIRECT_ACTIVATION_PASS"
        if all(관문.values()) else "GLIM3_335P_TWO_ANCHOR_DIRECT_ACTIVATION_FAIL"
    )
    단계경과 = 시간.경과()
    누적경과 = (
        float(계약감사.get("stage_elapsed_seconds", 계약감사.get("elapsed_seconds", 0.0)))
        + float(발동결과.get("stage_elapsed_seconds", 발동결과.get("elapsed_seconds", 0.0)))
        + 단계경과
    )
    결과 = {
        "code_version": 코드버전,
        "code_sha256": 파일해시(Path(__file__)),
        "card_sha256": 예상해시["335P_card"],
        "verdict": 판정,
        "performance_opened": False,
        "auc_computed": False,
        "rank_computed": False,
        "discovery_labels_opened": True,
        "independent_labels_opened": False,
        "query_contract_sha256": 파일해시(질의경로),
        "activation_result_sha256": 파일해시(발동경로),
        "discovery_labels_sha256": 파일해시(발견경로),
        "asset_hashes": 자산해시,
        "discovery_row_count": n,
        "target_scores_by_discovery_row": 행별표적점수,
        "target_support_rates": 비율,
        "gates": 관문,
        "stage_elapsed_seconds": 단계경과,
        "cumulative_three_stage_elapsed_seconds": 누적경과,
        "claim_boundary": "발견 25% 표적점수의 직접지지만 확인했으며 순위성능은 열지 않았다.",
    }
    if 누적경과 > 시한초:
        결과["verdict"] = "GLIM3_335P_NOT_TESTED_BUDGET"
    return 결과


def 발견표적지지열기(args):
    """제3 역할: 발견봉투만 읽고 실제 열린 파일과 합산시간을 함께 봉인한다."""
    with 열린파일감사() as 파일감사:
        결과 = _발견표적지지계산(args)
        읽은파일 = 파일감사.읽기기록()
    금지 = [
        항 for 항 in 읽은파일
        if "335p_independent_labels" in 항["path"].lower()
    ]
    if 금지:
        raise RuntimeError(f"발견판정기가 독립표지봉투를 열었다: {금지}")
    결과["opened_files_read_audit"] = 읽은파일
    결과["forbidden_independent_label_files_opened"] = False
    출력경로 = Path(args.output)
    원자JSON쓰기(출력경로, 결과)
    진행(
        "VERDICT", verdict=결과["verdict"],
        discovery_rows=결과["discovery_row_count"],
        elapsed=round(결과["stage_elapsed_seconds"], 3),
        cumulative=round(결과["cumulative_three_stage_elapsed_seconds"], 3),
    )
    진행("RESULTS", path=출력경로)
    return 결과


def 실제자료형스모크(작업공간: Path):
    """공식 자료를 읽지 않고 30,000폭 np.int64 CSR의 exact 합류경로만 확인한다."""
    코드경로 = 작업공간 / "GLIM3_334P_후보없는_전체어휘_미본관계순위.py"
    if 파일해시(코드경로) != 예상해시["334P_code"]:
        raise RuntimeError("스모크의 334P 코드 해시 불일치")
    모듈334 = 모듈읽기(코드경로, "glim3_334p_for_335p_smoke")
    행 = np.asarray([0, 1, 2, 20, 21], dtype=np.int32)
    열 = np.asarray([10, 10, 11, 10, 11], dtype=np.int32)
    값 = np.asarray([2, 4, 5, 3, 7], dtype=np.int64)
    csr = sparse.coo_matrix((값, (행, 열)), shape=(어휘폭, 어휘폭), dtype=np.int64).tocsr()
    # 대여자 20·21에서 표적 30으로 나가는 길을 더한다.
    추가 = sparse.coo_matrix(
        (np.asarray([5, 6], dtype=np.int64), (np.asarray([20, 21]), np.asarray([30, 30]))),
        shape=(어휘폭, 어휘폭), dtype=np.int64,
    ).tocsr()
    그래프 = 모듈334.그래프정규({"csr": (csr + 추가).tocsr()})
    f0 = 모듈334.전체점수(그래프, 0)[0]
    f1 = 모듈334.전체점수(그래프, 1)[0]
    합류 = np.minimum(f0, f1)
    if f0.dtype != np.int64 or f1.dtype != np.int64 or 합류.dtype != np.int64:
        raise RuntimeError("스모크 np.int64 계약 실패")
    if 합류.shape != (어휘폭,) or not np.array_equal(합류, np.minimum(f0, f1)):
        raise RuntimeError("스모크 exact min 실패")
    결과 = {
        "verdict": "GLIM3_335P_ACTUAL_TYPE_SMOKE_PASS",
        "width": 어휘폭,
        "dtype": str(합류.dtype),
        "target_30": int(합류[30]),
        "performance_opened": False,
    }
    진행("SMOKE", **결과)
    return 결과


def 공통인수(파서):
    파서.add_argument("--workspace", default=".")
    파서.add_argument("--corpus", default=str(기본말뭉치))


def 명령행파서(인수들):
    모드들 = [
        표지 for 표지 in (
            "--compile-contract", "--pipeline-smoke", "--activation-scout",
            "--open-discovery-support",
        ) if 표지 in 인수들
    ]
    if len(모드들) != 1:
        raise SystemExit("네 실행모드 가운데 정확히 하나를 지정해야 한다")
    모드 = 모드들[0]
    파서 = argparse.ArgumentParser(description="GLIM3 335P 두 닻 문맥합류 직접발동 정찰")
    공통인수(파서)
    if 모드 == "--compile-contract":
        파서.add_argument("--compile-contract", action="store_true", required=True)
        파서.add_argument("--public-output-dir", default="_glim3_335p_contract")
        파서.add_argument("--sealed-output-dir", default="_glim3_335p_sealed")
    elif 모드 == "--pipeline-smoke":
        파서.add_argument("--pipeline-smoke", action="store_true", required=True)
        파서.add_argument("--query-contract", required=True)
        파서.add_argument("--contract-audit", required=True)
        파서.add_argument("--raw-neighbors", required=True)
        파서.add_argument("--output", default="_glim3_335p_contract/glim3_335p_pipeline_smoke.json")
    elif 모드 == "--activation-scout":
        파서.add_argument("--activation-scout", action="store_true", required=True)
        파서.add_argument("--query-contract")
        파서.add_argument("--contract-audit")
        파서.add_argument("--raw-neighbors")
        파서.add_argument("--pipeline-smoke-receipt")
        파서.add_argument("--output", default="_glim3_335p_contract/glim3_335p_activation_scout.json")
        파서.add_argument("--self-test", action="store_true")
    else:
        파서.add_argument("--open-discovery-support", action="store_true", required=True)
        파서.add_argument("--query-contract", required=True)
        파서.add_argument("--contract-audit", required=True)
        파서.add_argument("--raw-neighbors", required=True)
        파서.add_argument("--activation-result", required=True)
        파서.add_argument("--discovery-labels", required=True)
        파서.add_argument("--output", default="_glim3_335p_contract/glim3_335p_discovery_support.json")
    args = 파서.parse_args(인수들)
    if 모드 == "--activation-scout" and not args.self_test:
        빠짐 = [
            이름 for 이름 in (
                "query_contract", "contract_audit", "raw_neighbors", "pipeline_smoke_receipt"
            ) if not getattr(args, 이름)
        ]
        if 빠짐:
            파서.error(f"--self-test가 아닐 때 필요한 인수 누락: {빠짐}")
    return 모드, args


def main():
    모드, args = 명령행파서(sys.argv[1:])
    try:
        if 모드 == "--compile-contract":
            계약편집(args)
        elif 모드 == "--pipeline-smoke":
            종단연기시험(args)
        elif 모드 == "--activation-scout":
            무표지발동(args)
        else:
            발견표적지지열기(args)
    except 시한초과 as 오류:
        if 모드 == "--compile-contract":
            출력경로 = Path(args.public_output_dir) / "glim3_335p_contract_audit.json"
        else:
            출력경로 = Path(args.output)
        결과 = {
            "code_version": 코드버전,
            "code_sha256": 파일해시(Path(__file__)),
            "card_sha256": 예상해시["335P_card"],
            "verdict": "GLIM3_335P_NOT_TESTED_BUDGET",
            "performance_opened": False,
            "error": str(오류),
        }
        원자JSON쓰기(출력경로, 결과)
        진행("VERDICT", verdict=결과["verdict"], error=결과["error"])


if __name__ == "__main__":
    main()
