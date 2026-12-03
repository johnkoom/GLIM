#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 337P — 두 닻 문맥합류 새 자연표본 재현.

335P의 exact 정수 ``min(F(a1), F(a2))``을 바꾸지 않는다. 이미 사용한
334P 512문서를 제외한 새 자연문서에서 계약, 실제형 연기시험, 무표지 발동,
표지봉인을 서로 다른 프로세스로 실행한다.

실행 순서::

    python GLIM3_337P_두닻문맥합류_새자연표본재현.py --self-test
    python GLIM3_337P_두닻문맥합류_새자연표본재현.py --compile-contract
    python GLIM3_337P_두닻문맥합류_새자연표본재현.py --pipeline-smoke
    python GLIM3_337P_두닻문맥합류_새자연표본재현.py --activation-scout
    python GLIM3_337P_두닻문맥합류_새자연표본재현.py --seal-labels

앞의 세 공식 단계가 PASS하기 전에는 표지파일이 생기지 않는다. 이 실행기는
성능 AUC, 상위적중, MRR을 열지 않는다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


코드버전 = "GLIM3_337P_NEW_NATURAL_SAMPLE_REPLICATION_V2"
어휘폭 = 30_000
공통우주하한 = 20_000
총시한초 = 600.0
기대수율 = {"기존": 96, "추가": 68}
첫닻뒤섞기씨앗 = 335_201
둘째닻뒤섞기씨앗 = 335_202

기본작업공간 = Path(__file__).resolve().parent
기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기본공개폴더 = 기본작업공간 / "_glim3_337p_contract"
기본봉인폴더 = 기본작업공간 / "_glim3_337p_sealed"

동결해시 = {
    "335P_code": "49974065f17b6eedc818d0c2fc0402a7ecc3a94048bdf8e3d53f4d5d65466fb5",
    "335P_card": "71514e60ca100a97ade5f06e0c4aea6338ca51b1f9351761267a9208bf4f0377",
    "334P_graph20_structure": "28bd4b31d3cc816dc329a8d194ed4f15cb902a4f7f17c3a25471fec7b4bc99f1",
}


def 진행(표지: str, **값) -> None:
    꼬리 = " ".join(f"{열쇠}={값[열쇠]}" for 열쇠 in sorted(값))
    print(f"[{표지}] {꼬리}", flush=True)


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        while True:
            조각 = 손잡이.read(1 << 20)
            if not 조각:
                break
            해시.update(조각)
    return 해시.hexdigest()


def 원자JSON쓰기(경로: Path, 내용) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_name(경로.name + f".tmp.{os.getpid()}")
    원시 = (json.dumps(내용, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    try:
        with 임시.open("wb") as 손잡이:
            손잡이.write(원시)
            손잡이.flush()
            os.fsync(손잡이.fileno())
        os.replace(임시, 경로)
    finally:
        if 임시.exists():
            임시.unlink()


def 배타JSON쓰기(경로: Path, 내용) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    원시 = (json.dumps(내용, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    with 경로.open("xb") as 손잡이:
        손잡이.write(원시)
        손잡이.flush()
        os.fsync(손잡이.fileno())


def JSON읽기(경로: Path):
    with 경로.open("r", encoding="utf-8") as 손잡이:
        return json.load(손잡이)


def 모듈읽기(경로: Path, 이름: str):
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    if 명세 is None or 명세.loader is None:
        raise RuntimeError(f"모듈 적재 실패: {경로}")
    모듈 = importlib.util.module_from_spec(명세)
    sys.modules[이름] = 모듈
    명세.loader.exec_module(모듈)
    return 모듈


def 현재파일들(작업공간: Path, 공개폴더: Path, 봉인폴더: Path):
    return {
        "code": Path(__file__).resolve(),
        "card": 작업공간 / "GLIM3_337P_두닻문맥합류_새자연표본재현카드.md",
        "source335": 작업공간 / "GLIM3_335P_두닻문맥합류_직접발동정찰.py",
        "source335_card": 작업공간 / "GLIM3_335P_두닻문맥합류_직접발동카드.md",
        "query": 공개폴더 / "glim3_337p_unlabeled_queries.json",
        "audit": 공개폴더 / "glim3_337p_contract_audit.json",
        "smoke": 공개폴더 / "glim3_337p_pipeline_smoke.json",
        "activation": 공개폴더 / "glim3_337p_activation_scout.json",
        "seal_receipt": 공개폴더 / "glim3_337p_label_seal_receipt.json",
        "labels": 봉인폴더 / "glim3_337p_labels.json",
    }


class 시계:
    def __init__(self):
        self.시작 = time.perf_counter()

    def 경과(self) -> float:
        return time.perf_counter() - self.시작

    def 확인(self, 단계: str, 누적이전: float = 0.0, **_정보) -> None:
        누적 = 누적이전 + self.경과()
        if 누적 > 총시한초:
            raise TimeoutError(f"{단계}: 누적 {누적:.3f}초 > {총시한초:.1f}초")


def 선택해시(문서해시: str, 위치: int) -> str:
    원시 = f"337P-TRIPLE|{문서해시}|{int(위치)}".encode("ascii")
    return hashlib.sha256(원시).hexdigest()


def 성분번호들(행들, 표적들, 추가키: str | None = None):
    부모 = {}

    def 찾기(값):
        부모.setdefault(값, 값)
        while 부모[값] != 값:
            부모[값] = 부모[부모[값]]
            값 = 부모[값]
        return 값

    def 합치기(앞, 뒤):
        앞뿌리, 뒤뿌리 = 찾기(앞), 찾기(뒤)
        if 앞뿌리 != 뒤뿌리:
            부모[뒤뿌리] = 앞뿌리

    for 행 in 행들:
        cid = int(행["contract_id"])
        끝점 = [int(행["a1"]), int(행["a2"]), int(표적들[cid])]
        if 추가키 is not None:
            끝점.append(int(행[추가키]))
        for 값 in 끝점:
            찾기(값)
        for 값 in 끝점[1:]:
            합치기(끝점[0], 값)

    뿌리번호 = {}
    결과 = []
    for 행 in 행들:
        뿌리 = 찾기(int(행["a1"]))
        if 뿌리 not in 뿌리번호:
            뿌리번호[뿌리] = len(뿌리번호)
        결과.append(뿌리번호[뿌리])
    return 결과


def 성분분포(성분들):
    수 = collections.Counter(int(값) for 값 in 성분들)
    질의수 = len(성분들)
    제곱합 = sum(개수 * 개수 for 개수 in 수.values())
    return {
        "query_count": 질의수,
        "component_count": len(수),
        "max_query_share": max(수.values()) / 질의수 if 질의수 else None,
        "kish_effective_components": 질의수 * 질의수 / 제곱합 if 제곱합 else 0.0,
    }


def 성분집계감사(행들, 표적들):
    성분들 = {
        "main": 성분번호들(행들, 표적들),
        "D1": 성분번호들(행들, 표적들, "d_a1"),
        "D2": 성분번호들(행들, 표적들, "d_a2"),
    }
    전체 = {이름: 성분분포(값) for 이름, 값 in 성분들.items()}
    구간 = {이름: {} for 이름 in 성분들}
    for 이름, 값 in 성분들.items():
        for 층 in ("기존", "추가"):
            골라낸 = [값[i] for i, 행 in enumerate(행들) if 행["segment"] == 층]
            구간[이름][층] = 성분분포(골라낸)
    관문 = all(
        구간[이름][층]["component_count"] >= 32
        and 구간[이름][층]["kish_effective_components"] >= 30
        and 구간[이름][층]["max_query_share"] <= 0.10
        for 이름 in 성분들
        for 층 in ("기존", "추가")
    )
    return {"overall_by_arm": 전체, "segments_by_arm": 구간, "segment_gates_passed": 관문}


def 자산준비(args, 시간: 시계):
    작업공간 = Path(args.workspace).resolve()
    말뭉치 = Path(args.corpus).resolve()
    공개폴더 = Path(args.public_output_dir).resolve()
    봉인폴더 = Path(args.sealed_output_dir).resolve()
    파일들 = 현재파일들(작업공간, 공개폴더, 봉인폴더)
    for 이름 in ("code", "card", "source335", "source335_card"):
        if not 파일들[이름].is_file():
            raise FileNotFoundError(파일들[이름])
    if 파일해시(파일들["source335"]) != 동결해시["335P_code"]:
        raise RuntimeError("335P 실행코드 SHA-256 표류")
    if 파일해시(파일들["source335_card"]) != 동결해시["335P_card"]:
        raise RuntimeError("335P 카드 SHA-256 표류")
    m335 = 모듈읽기(파일들["source335"], "glim3_335p_frozen_for_337p")
    경로들, _공식결과, m334, m322, 자산해시 = m335.동결자산검증(
        작업공간, 말뭉치, 표지허용=False
    )
    낱말들 = m335.어휘읽기(경로들["334P_vocabulary"], m322)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    큰그래프 = m335.장읽기(
        경로들["334P_graph20_file"], m334, 동결해시["334P_graph20_structure"]
    )
    시간.확인("asset_load")
    빈도, _문서빈도, 시험문서, 훑기감사 = m334.자료와시험문서훑기(
        말뭉치, 낱말번호, 시간.확인, lambda *_인수, **_키워드: None
    )
    쌍자료 = m334.완전행쌍통과(
        말뭉치, 낱말번호, 시간.확인, lambda *_인수, **_키워드: None
    )
    원시csr, 원시csc = m334.원시이웃장(쌍자료["full_pairs"])
    시간.확인("corpus_contract")
    return {
        "workspace": 작업공간,
        "corpus": 말뭉치,
        "public_dir": 공개폴더,
        "sealed_dir": 봉인폴더,
        "files": 파일들,
        "m335": m335,
        "m334": m334,
        "m322": m322,
        "asset_paths": 경로들,
        "asset_hashes": 자산해시,
        "words": 낱말들,
        "word_to_id": 낱말번호,
        "graph20": 큰그래프,
        "frequency": 빈도,
        "test_documents": 시험문서,
        "scan_audit": 훑기감사,
        "pair_data": 쌍자료,
        "raw_csr": 원시csr,
        "raw_csc": 원시csc,
    }


def 새표본재생(상태, 시간: 시계):
    m334, m335 = 상태["m334"], 상태["m335"]
    빈도, 큰그래프 = 상태["frequency"], 상태["graph20"]
    시험문서, 쌍자료 = 상태["test_documents"], 상태["pair_data"]
    원시csr, 원시csc = 상태["raw_csr"], 상태["raw_csc"]

    원배선, _ = m334.출발뒤섞기만들기(빈도, 큰그래프, m334.출발뒤섞기씨앗)
    원질의, 원정답, _자격문서, _발동감사 = m334.고정질의만들기(
        시험문서, 쌍자료["full_pairs"], 원배선, 원시csr, 원시csc, 큰그래프
    )
    if len(원질의) != 512 or len({행["doc_hash"] for 행 in 원질의}) != 512:
        raise RuntimeError("334P 사용문서 512개 재생 실패")
    이미쓴문서 = {행["doc_hash"] for 행 in 원질의}
    이미쓴쌍 = {
        (int(행["source"]), int(원정답[str(행["query_id"])])) for 행 in 원질의
    }

    첫배선, 첫감사 = m334.출발뒤섞기만들기(빈도, 큰그래프, 첫닻뒤섞기씨앗)
    둘째배선, 둘째감사 = m334.출발뒤섞기만들기(빈도, 큰그래프, 둘째닻뒤섞기씨앗)
    선택 = []
    제외 = collections.Counter()
    남은문서 = {}
    for 구간 in ("기존", "추가"):
        문서들 = sorted(
            (문서 for 문서 in 시험문서[구간] if 문서["doc_hash"] not in 이미쓴문서),
            key=lambda 문서: 문서["doc_hash"],
        )
        남은문서[구간] = len(문서들)
        for 문서 in 문서들:
            위치쌍 = {
                int(위치): (int(출발), int(도착))
                for 위치, 출발, 도착 in 문서["pairs"]
            }
            후보 = []
            for 위치, (둘째닻, 표적) in 위치쌍.items():
                앞 = 위치쌍.get(위치 - 1)
                if 앞 is None or int(앞[1]) != 둘째닻:
                    제외["not_consecutive_triple"] += 1
                    continue
                첫닻 = int(앞[0])
                if (둘째닻, 표적) in 이미쓴쌍:
                    제외["old_exact_pair"] += 1
                    continue
                if len({첫닻, 둘째닻, 표적}) != 3:
                    제외["non_distinct_real_triple"] += 1
                    continue
                첫뒤, 둘째뒤 = int(첫배선[첫닻]), int(둘째배선[둘째닻])
                if 첫뒤 == 첫닻 or 둘째뒤 == 둘째닻:
                    제외["derangement_fixed_point"] += 1
                    continue
                if len({첫닻, 둘째닻, 첫뒤, 둘째뒤}) != 4:
                    제외["four_anchor_collision"] += 1
                    continue
                우주 = m335.공통우주(
                    (첫닻, 둘째닻, 첫뒤, 둘째뒤), 원시csr, 원시csc, m334
                )
                우주크기 = int(np.count_nonzero(우주))
                if 우주크기 < 공통우주하한:
                    제외["universe_below_20000"] += 1
                    continue
                if not bool(우주[표적]):
                    제외["target_outside_common_universe"] += 1
                    continue
                누출 = any(
                    닻 * 어휘폭 + 표적 in 쌍자료["full_pairs"]
                    or 표적 * 어휘폭 + 닻 in 쌍자료["full_pairs"]
                    for 닻 in (첫닻, 둘째닻, 첫뒤, 둘째뒤)
                )
                if 누출:
                    제외["raw_direct_pair_leak"] += 1
                    continue
                해시 = 선택해시(문서["doc_hash"], 위치)
                후보.append(
                    {
                        "segment": 구간,
                        "doc_hash": 문서["doc_hash"],
                        "word_position": int(위치),
                        "a1": 첫닻,
                        "a2": 둘째닻,
                        "d_a1": 첫뒤,
                        "d_a2": 둘째뒤,
                        "common_universe_size": 우주크기,
                        "selection_sha256": 해시,
                        "target": int(표적),
                    }
                )
            if 후보:
                선택.append(min(후보, key=lambda 행: 행["selection_sha256"]))
            else:
                제외["document_without_eligible_triple"] += 1
        시간.확인(f"new_sample_{구간}")

    선택.sort(key=lambda 행: (0 if 행["segment"] == "기존" else 1, 행["doc_hash"]))
    표적들 = {}
    공개행 = []
    for 번호, 행 in enumerate(선택):
        표적들[번호] = int(행["target"])
        공개행.append(
            {
                "contract_id": 번호,
                "segment": 행["segment"],
                "doc_hash": 행["doc_hash"],
                "word_position": int(행["word_position"]),
                "a1": int(행["a1"]),
                "a2": int(행["a2"]),
                "d_a1": int(행["d_a1"]),
                "d_a2": int(행["d_a2"]),
                "common_universe_size": int(행["common_universe_size"]),
                "selection_sha256": 행["selection_sha256"],
            }
        )

    수율 = collections.Counter(행["segment"] for 행 in 공개행)
    감사 = {
        "old_334p_documents_excluded": len(이미쓴문서),
        "old_exact_pairs_excluded_from_reuse_set": len(이미쓴쌍),
        "remaining_test_documents": 남은문서,
        "selected_rows_by_segment": {구간: 수율[구간] for 구간 in ("기존", "추가")},
        "selected_rows_total": len(공개행),
        "document_duplicates": len(공개행) - len({행["doc_hash"] for 행 in 공개행}),
        "exclusion_counts": dict(제외),
        "derangement_audit": {"a1": 첫감사, "a2": 둘째감사},
    }
    return 공개행, 표적들, 감사


def 계약편집(args):
    시간 = 시계()
    상태 = 자산준비(args, 시간)
    파일들 = 상태["files"]
    if 파일들["labels"].exists():
        raise RuntimeError("337P 표지가 이미 존재한다. 새 계약으로 덮어쓸 수 없다")
    공개행, 표적들, 수율감사 = 새표본재생(상태, 시간)
    성분감사 = 성분집계감사(공개행, 표적들)
    실제수율 = collections.Counter(행["segment"] for 행 in 공개행)
    수율통과 = all(실제수율[구간] == 기대수율[구간] for 구간 in 기대수율)
    무표지 = all(
        not any(열쇠 in 행 for 열쇠 in ("target", "answer", "component", "label"))
        for 행 in 공개행
    )
    계약통과 = (
        수율통과
        and 성분감사["segment_gates_passed"]
        and 수율감사["document_duplicates"] == 0
        and 무표지
    )
    판정 = "GLIM3_337P_CONTRACT_PASS" if 계약통과 else (
        "GLIM3_337P_NOT_TESTED_INPUT_DRIFT" if not 수율통과 else
        "GLIM3_337P_NOT_TESTED_LOW_DIVERSITY"
    )
    코드해시, 카드해시 = 파일해시(파일들["code"]), 파일해시(파일들["card"])
    질의자료 = {
        "code_version": 코드버전,
        "compiler_code_sha256": 코드해시,
        "card_sha256": 카드해시,
        "asset_hashes": 상태["asset_hashes"] | {
            "graph20_structure": 동결해시["334P_graph20_structure"],
            "source_335P_code": 동결해시["335P_code"],
            "source_335P_card": 동결해시["335P_card"],
        },
        "labels_present": False,
        "rows": 공개행,
    }
    원자JSON쓰기(파일들["query"], 질의자료)
    질의해시 = 파일해시(파일들["query"])
    감사 = {
        "code_version": 코드버전,
        "compiler_code_sha256": 코드해시,
        "card_sha256": 카드해시,
        "verdict": 판정,
        "performance_opened": False,
        "score_vectors_computed": 0,
        "labels_created": False,
        "query_contract_sha256": 질의해시,
        "yield_audit": 수율감사,
        "component_audit_aggregate_only": 성분감사,
        "individual_targets_or_components_written": False,
        "elapsed_seconds": 시간.경과(),
        "cumulative_elapsed_seconds": 시간.경과(),
    }
    원자JSON쓰기(파일들["audit"], 감사)
    진행("VERDICT", verdict=판정, rows=len(공개행), elapsed=round(시간.경과(), 3))
    return 0 if 계약통과 else 2


def 공개계약검증(상태):
    파일들 = 상태["files"]
    질의, 감사 = JSON읽기(파일들["query"]), JSON읽기(파일들["audit"])
    현재코드, 현재카드 = 파일해시(파일들["code"]), 파일해시(파일들["card"])
    if 감사.get("verdict") != "GLIM3_337P_CONTRACT_PASS":
        raise RuntimeError("337P 계약 PASS 영수증이 없다")
    if 파일해시(파일들["query"]) != 감사.get("query_contract_sha256"):
        raise RuntimeError("337P 질의장 SHA-256 불일치")
    if 질의.get("compiler_code_sha256") != 현재코드 or 감사.get("compiler_code_sha256") != 현재코드:
        raise RuntimeError("계약 뒤 실행코드가 바뀌었다")
    if 질의.get("card_sha256") != 현재카드 or 감사.get("card_sha256") != 현재카드:
        raise RuntimeError("계약 뒤 카드가 바뀌었다")
    행들 = 질의.get("rows", [])
    if 질의.get("labels_present") is not False or any(
        any(열쇠 in 행 for 열쇠 in ("target", "answer", "component", "label")) for 행 in 행들
    ):
        raise RuntimeError("공개 질의장에 표지 또는 성분번호가 섞였다")
    분포 = collections.Counter(행["segment"] for 행 in 행들)
    if any(분포[구간] != 기대수율[구간] for 구간 in 기대수율) or len(행들) != 164:
        raise RuntimeError("337P 공개 수율 불일치")
    if len({행["doc_hash"] for 행 in 행들}) != len(행들):
        raise RuntimeError("337P 공개 질의장 문서중복")
    return 행들, 감사


def 흐름함수(상태):
    캐시 = {}

    def 흐름(닻: int):
        열쇠 = int(닻)
        if 열쇠 not in 캐시:
            점수, _비용 = 상태["m334"].전체점수(상태["graph20"], 열쇠)
            if 점수.shape != (어휘폭,) or 점수.dtype != np.int64:
                raise RuntimeError("CCTC 흐름의 모양 또는 자료형 불일치")
            캐시[열쇠] = 점수
        return 캐시[열쇠]

    return 흐름


def 한행흐름(상태, 흐름, 행):
    a1, a2, d1, d2 = (int(행[키]) for 키 in ("a1", "a2", "d_a1", "d_a2"))
    f1, f2 = 흐름(a1), 흐름(a2)
    fd1, fd2 = 흐름(d1), 흐름(d2)
    return {
        "M": np.minimum(f1, f2),
        "S1": f1,
        "S2": f2,
        "D1": np.minimum(fd1, f2),
        "D2": np.minimum(f1, fd2),
    }


def 우주만들기(상태, 행):
    닻들 = tuple(int(행[키]) for 키 in ("a1", "a2", "d_a1", "d_a2"))
    우주 = 상태["m335"].공통우주(
        닻들, 상태["raw_csr"], 상태["raw_csc"], 상태["m334"]
    )
    if int(np.count_nonzero(우주)) != int(행["common_universe_size"]):
        raise RuntimeError("공통우주 크기 재생 불일치")
    return 우주


def 금지표지열림(읽기기록) -> bool:
    금지이름 = (
        "glim3_337p_labels",
        "glim3_335p_independent_labels",
        "glim3_335p_discovery_labels",
        "glim3_334p_labels_sealed",
    )
    return any(any(이름 in 항["path"].lower() for 이름 in 금지이름) for 항 in 읽기기록)


def 연기시험(args):
    시간 = 시계()
    작업공간 = Path(args.workspace).resolve()
    공개폴더 = Path(args.public_output_dir).resolve()
    봉인폴더 = Path(args.sealed_output_dir).resolve()
    파일들 = 현재파일들(작업공간, 공개폴더, 봉인폴더)
    m335감사용 = 모듈읽기(파일들["source335"], "glim3_335p_audit_for_337p_smoke")
    with m335감사용.열린파일감사() as 파일감사:
        상태 = 자산준비(args, 시간)
        행들, 계약감사 = 공개계약검증(상태)
        누적이전 = float(계약감사["cumulative_elapsed_seconds"])
        흐름 = 흐름함수(상태)
        느린불일치 = 0
        전체자료형 = True
        전체경로 = 0
        참조행 = []
        for 구간 in ("기존", "추가"):
            후보 = sorted(
                (행 for 행 in 행들 if 행["segment"] == 구간),
                key=lambda 행: hashlib.sha256(
                    f"337P-SMOKE|{행['doc_hash']}|{행['contract_id']}".encode("ascii")
                ).digest(),
            )[:8]
            참조행.extend(후보)
        참조닻 = {
            int(행[키]) for 행 in 참조행 for 키 in ("a1", "a2", "d_a1", "d_a2")
        }
        장상수 = 상태["m334"].그래프상계상수(상태["graph20"])
        최대상계 = 0
        for 닻 in sorted(참조닻):
            빠름 = 흐름(닻)
            느림 = 상태["m334"].느린주력전체점수(상태["graph20"], 닻)
            최대상계 = max(
                최대상계,
                int(상태["m334"].정수상계(상태["graph20"], 닻, 장상수)),
            )
            느린불일치 += int(
                빠름.dtype != np.int64
                or 느림.dtype != np.int64
                or not np.array_equal(빠름, 느림)
            )

        for 번호, 행 in enumerate(참조행, 1):
            시간.확인("actual_dtype_16_row_smoke", 누적이전)
            우주 = 우주만들기(상태, 행)
            팔 = 한행흐름(상태, 흐름, 행)
            전체자료형 &= all(
                점수.dtype == np.int64
                and 점수.shape == (어휘폭,)
                and not bool(np.any(점수 < 0))
                for 점수 in 팔.values()
            )
            if not bool(np.any(우주)):
                raise RuntimeError("연기시험 공통우주가 비었다")
            전체경로 += 1
            if 번호 % 8 == 0:
                진행("SMOKE", rows=번호, total=len(참조행))
    읽기기록 = 파일감사.읽기기록()
    표지접근 = 금지표지열림(읽기기록)
    누적 = float(계약감사["cumulative_elapsed_seconds"]) + 시간.경과()
    관문 = {
        "actual_16_rows_eight_per_segment_executed": 전체경로 == 16,
        "np_int64_all_score_vectors": bool(전체자료형),
        "int64_upper_bound": 최대상계 < (1 << 63),
        "slow_reference_array_equal": 느린불일치 == 0,
        "labels_unopened": not 표지접근,
        "cumulative_elapsed_le_600": 누적 <= 총시한초,
    }
    판정 = "GLIM3_337P_PIPELINE_SMOKE_PASS" if all(관문.values()) else "GLIM3_337P_PIPELINE_SMOKE_FAIL"
    결과 = {
        "code_version": 코드버전,
        "code_sha256": 파일해시(파일들["code"]),
        "card_sha256": 파일해시(파일들["card"]),
        "query_contract_sha256": 파일해시(파일들["query"]),
        "verdict": 판정,
        "gates": 관문,
        "reference_rows_per_segment": 8,
        "reference_anchor_count": len(참조닻),
        "int64_score_upper_bound": {"max": 최대상계, "limit_exclusive": 1 << 63},
        "opened_files": 읽기기록,
        "performance_opened": False,
        "labels_opened": False,
        "elapsed_seconds": 시간.경과(),
        "cumulative_elapsed_seconds": 누적,
    }
    원자JSON쓰기(파일들["smoke"], 결과)
    진행("VERDICT", verdict=판정, elapsed=round(시간.경과(), 3))
    return 0 if all(관문.values()) else 2


def 발동정찰(args):
    시간 = 시계()
    작업공간 = Path(args.workspace).resolve()
    공개폴더 = Path(args.public_output_dir).resolve()
    봉인폴더 = Path(args.sealed_output_dir).resolve()
    파일들 = 현재파일들(작업공간, 공개폴더, 봉인폴더)
    연기 = JSON읽기(파일들["smoke"])
    if 연기.get("verdict") != "GLIM3_337P_PIPELINE_SMOKE_PASS":
        raise RuntimeError("337P 실제형 연기시험 PASS가 없다")
    m335감사용 = 모듈읽기(파일들["source335"], "glim3_335p_audit_for_337p_activation")
    with m335감사용.열린파일감사() as 파일감사:
        상태 = 자산준비(args, 시간)
        행들, 계약감사 = 공개계약검증(상태)
        현재코드, 현재카드, 현재질의 = (
            파일해시(파일들["code"]), 파일해시(파일들["card"]), 파일해시(파일들["query"])
        )
        if (
            연기.get("code_sha256") != 현재코드
            or 연기.get("card_sha256") != 현재카드
            or 연기.get("query_contract_sha256") != 현재질의
        ):
            raise RuntimeError("연기시험 뒤 코드·카드·질의장이 바뀌었다")
        누적이전 = float(연기["cumulative_elapsed_seconds"])
        흐름 = 흐름함수(상태)
        양성 = 0
        차이 = collections.Counter()
        전체자료형 = True
        고정점 = collections.Counter()
        장상수 = 상태["m334"].그래프상계상수(상태["graph20"])
        최대상계 = 0
        for 번호, 행 in enumerate(행들, 1):
            시간.확인("label_free_activation", 누적이전)
            우주 = 우주만들기(상태, 행)
            팔 = 한행흐름(상태, 흐름, 행)
            전체자료형 &= all(
                점수.dtype == np.int64
                and 점수.shape == (어휘폭,)
                and not bool(np.any(점수 < 0))
                for 점수 in 팔.values()
            )
            for 닻 in (int(행[키]) for 키 in ("a1", "a2", "d_a1", "d_a2")):
                최대상계 = max(
                    최대상계,
                    int(상태["m334"].정수상계(상태["graph20"], 닻, 장상수)),
                )
            양성 += int(bool(np.any(팔["M"][우주] > 0)))
            for 이름 in ("S1", "S2", "D1", "D2"):
                차이[이름] += int(not np.array_equal(팔["M"][우주], 팔[이름][우주]))
            고정점["D1"] += int(int(행["a1"]) == int(행["d_a1"]))
            고정점["D2"] += int(int(행["a2"]) == int(행["d_a2"]))
            if 번호 % 32 == 0:
                진행("ACTIVATION", rows=번호, total=len(행들))
    읽기기록 = 파일감사.읽기기록()
    비율 = {이름: 차이[이름] / len(행들) for 이름 in ("S1", "S2", "D1", "D2")}
    양성률 = 양성 / len(행들)
    누적 = float(연기["cumulative_elapsed_seconds"]) + 시간.경과()
    관문 = {
        "positive_row_rate_ge_050": 양성률 >= 0.50,
        "M_differs_S1_ge_050": 비율["S1"] >= 0.50,
        "M_differs_S2_ge_050": 비율["S2"] >= 0.50,
        "M_differs_D1_ge_050": 비율["D1"] >= 0.50,
        "M_differs_D2_ge_050": 비율["D2"] >= 0.50,
        "derangement_fixed_rate_zero": 고정점["D1"] == 0 and 고정점["D2"] == 0,
        "np_int64_all_score_vectors": bool(전체자료형),
        "int64_upper_bound": 최대상계 < (1 << 63),
        "labels_unopened": not 금지표지열림(읽기기록),
        "cumulative_elapsed_le_600": 누적 <= 총시한초,
    }
    판정 = (
        "GLIM3_337P_TWO_ANCHOR_NEW_SAMPLE_ACTIVATION_PASS"
        if all(관문.values())
        else "GLIM3_337P_TWO_ANCHOR_NEW_SAMPLE_ACTIVATION_FAIL"
    )
    결과 = {
        "code_version": 코드버전,
        "code_sha256": 파일해시(파일들["code"]),
        "card_sha256": 파일해시(파일들["card"]),
        "query_contract_sha256": 파일해시(파일들["query"]),
        "pipeline_smoke_sha256": 파일해시(파일들["smoke"]),
        "verdict": 판정,
        "query_count": len(행들),
        "positive_row_rate": 양성률,
        "vector_difference_rates": 비율,
        "derangement_fixed_counts": dict(고정점),
        "int64_score_upper_bound": {"max": 최대상계, "limit_exclusive": 1 << 63},
        "gates": 관문,
        "opened_files": 읽기기록,
        "performance_opened": False,
        "labels_opened": False,
        "elapsed_seconds": 시간.경과(),
        "cumulative_elapsed_seconds": 누적,
    }
    원자JSON쓰기(파일들["activation"], 결과)
    진행("VERDICT", verdict=판정, elapsed=round(시간.경과(), 3))
    return 0 if all(관문.values()) else 2


def 표지봉인(args):
    시간 = 시계()
    작업공간 = Path(args.workspace).resolve()
    공개폴더 = Path(args.public_output_dir).resolve()
    봉인폴더 = Path(args.sealed_output_dir).resolve()
    파일들 = 현재파일들(작업공간, 공개폴더, 봉인폴더)
    if 파일들["labels"].exists():
        raise FileExistsError(f"337P 표지봉투가 이미 존재한다: {파일들['labels']}")
    연기, 발동 = JSON읽기(파일들["smoke"]), JSON읽기(파일들["activation"])
    if 연기.get("verdict") != "GLIM3_337P_PIPELINE_SMOKE_PASS":
        raise RuntimeError("연기시험 PASS 없이는 표지를 봉인할 수 없다")
    if 발동.get("verdict") != "GLIM3_337P_TWO_ANCHOR_NEW_SAMPLE_ACTIVATION_PASS":
        raise RuntimeError("무표지 발동 PASS 없이는 표지를 봉인할 수 없다")
    상태 = 자산준비(args, 시간)
    공개계약, _계약감사 = 공개계약검증(상태)
    현재코드, 현재카드, 현재질의 = (
        파일해시(파일들["code"]), 파일해시(파일들["card"]), 파일해시(파일들["query"])
    )
    for 영수증 in (연기, 발동):
        if (
            영수증.get("code_sha256") != 현재코드
            or 영수증.get("card_sha256") != 현재카드
            or 영수증.get("query_contract_sha256") != 현재질의
        ):
            raise RuntimeError("영수증과 현재 코드·카드·질의장 불일치")
    재생행, 표적들, _감사 = 새표본재생(상태, 시간)
    if 재생행 != 공개계약:
        raise RuntimeError("표지봉인 재생행이 공개 질의장과 다르다")
    봉투 = {
        "code_version": 코드버전,
        "kind": "new_natural_sample_labels_after_activation_pass",
        "code_sha256": 현재코드,
        "card_sha256": 현재카드,
        "query_contract_sha256": 현재질의,
        "pipeline_smoke_sha256": 파일해시(파일들["smoke"]),
        "activation_scout_sha256": 파일해시(파일들["activation"]),
        "answers": {str(번호): int(표적들[번호]) for 번호 in sorted(표적들)},
    }
    배타JSON쓰기(파일들["labels"], 봉투)
    영수증 = {
        "code_version": 코드버전,
        "verdict": "GLIM3_337P_LABELS_SEALED_AFTER_ACTIVATION_PASS",
        "query_contract_sha256": 현재질의,
        "labels_sha256": 파일해시(파일들["labels"]),
        "label_count": len(표적들),
        "performance_opened": False,
        "elapsed_seconds": 시간.경과(),
    }
    원자JSON쓰기(파일들["seal_receipt"], 영수증)
    진행("VERDICT", verdict=영수증["verdict"], labels=len(표적들))
    return 0


def 자기시험():
    행들 = [
        {"contract_id": 0, "segment": "기존", "a1": 1, "a2": 2, "d_a1": 4, "d_a2": 5},
        {"contract_id": 1, "segment": "추가", "a1": 6, "a2": 7, "d_a1": 8, "d_a2": 9},
        {"contract_id": 2, "segment": "기존", "a1": 2, "a2": 10, "d_a1": 11, "d_a2": 12},
    ]
    표적 = {0: 3, 1: 13, 2: 14}
    주성분 = 성분번호들(행들, 표적)
    if 주성분[0] != 주성분[2] or 주성분[0] == 주성분[1]:
        raise AssertionError("초변 성분 자기시험 실패")
    if 선택해시("00" * 32, 7) != 선택해시("00" * 32, 7):
        raise AssertionError("선택해시 결정성 실패")
    왼쪽 = np.asarray([0, 7, 3], dtype=np.int64)
    오른쪽 = np.asarray([2, 5, 3], dtype=np.int64)
    if not np.array_equal(np.minimum(왼쪽, 오른쪽), np.asarray([0, 5, 3], dtype=np.int64)):
        raise AssertionError("exact 정수 min 자기시험 실패")
    공개 = {
        "contract_id": 0,
        "segment": "기존",
        "doc_hash": "00" * 32,
        "word_position": 7,
        "a1": 1,
        "a2": 2,
        "d_a1": 4,
        "d_a2": 5,
        "common_universe_size": 20_001,
        "selection_sha256": 선택해시("00" * 32, 7),
    }
    if any(열쇠 in 공개 for 열쇠 in ("target", "answer", "component", "label")):
        raise AssertionError("무표지 질의행 자기시험 실패")
    진행("SELFTEST", verdict="PASS")
    return 0


def 명령행():
    파서 = argparse.ArgumentParser(description="GLIM3 337P 두 닻 문맥합류 새 자연표본 재현")
    방식 = 파서.add_mutually_exclusive_group(required=True)
    방식.add_argument("--self-test", action="store_true")
    방식.add_argument("--compile-contract", action="store_true")
    방식.add_argument("--pipeline-smoke", action="store_true")
    방식.add_argument("--activation-scout", action="store_true")
    방식.add_argument("--seal-labels", action="store_true")
    파서.add_argument("--workspace", default=str(기본작업공간))
    파서.add_argument("--corpus", default=str(기본말뭉치))
    파서.add_argument("--public-output-dir", default=str(기본공개폴더))
    파서.add_argument("--sealed-output-dir", default=str(기본봉인폴더))
    return 파서.parse_args()


def main():
    args = 명령행()
    if args.self_test:
        return 자기시험()
    if args.compile_contract:
        return 계약편집(args)
    if args.pipeline_smoke:
        return 연기시험(args)
    if args.activation_scout:
        return 발동정찰(args)
    if args.seal_labels:
        return 표지봉인(args)
    raise AssertionError("도달할 수 없는 실행모드")


if __name__ == "__main__":
    raise SystemExit(main())
