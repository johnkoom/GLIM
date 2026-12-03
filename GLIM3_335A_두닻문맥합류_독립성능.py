#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 335A 두 닻 문맥합류 독립성능판.

335P에서 동결한 두 낱말 문맥의 exact 정수 최솟값을 독립 196행에서 한 번만
평가한다. 개발 연기시험은 표지 봉투를 입력받지 않으며, 공식 모드만 마지막
심판 단계에서 독립 봉투를 한 번 읽는다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse


코드버전 = "GLIM3_335A_TWO_ANCHOR_INDEPENDENT_V1"
어휘폭 = 30_000
붓스트랩횟수 = 5_000
붓스트랩씨앗 = 335_701
시한초 = 600.0
기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")

기대해시 = {
    "335A_card": "c807bbf4659422f980823a39c27ffd8919c10ad2abf46991e8ef77d2b1f4163c",
    "335P_card": "71514e60ca100a97ade5f06e0c4aea6338ca51b1f9351761267a9208bf4f0377",
    "335P_code": "49974065f17b6eedc818d0c2fc0402a7ecc3a94048bdf8e3d53f4d5d65466fb5",
    "contract_audit": "06853102b1d344d0373842d23938940b1503bebf4a6df5a6e385b28b9a6c7e23",
    "query_contract": "e1993567255b29b741856fbffbbdc03c9880addfb7c464ffe51173242d085756",
    "raw_neighbors": "750ec161f55ce0802f0a7f5970597508236227a992a126196aa4bd2c512112ae",
    "335P_smoke": "ae586ad73eb6e12a5104e2bce255d363bf2cb10c94eccfb4ebba12ba5b117a2f",
    "335P_activation": "7e0ecc14a793e69c3cf86bb76c361de51556961992f8ec9824888abcfdeb037d",
    "335P_discovery": "7fe781892177b36a42ff779d712dda6fd830060f26cc9bceafd4546916cd428b",
    "independent_labels": "5cf03cbea9aa92bcbf995863c4cf24c5d2a31c25f5359b3a2d32d348172185f7",
    "graph10_file": "75549fde313e2d19d81971c71c8d71c5438b978394cfeb745eee6c9658b94583",
    "graph10_structure": "7b606a6dbee45d93463e77ed1fce7e8287db7340db032a211a83f816f2c1173a",
}

독립표지열림 = False


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        while True:
            조각 = 손잡이.read(1 << 20)
            if not 조각:
                break
            해시.update(조각)
    return 해시.hexdigest()


def 모듈읽기(경로: Path, 이름: str):
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    if 명세 is None or 명세.loader is None:
        raise RuntimeError(f"모듈을 읽을 수 없다: {경로}")
    모듈 = importlib.util.module_from_spec(명세)
    명세.loader.exec_module(모듈)
    return 모듈


class 시계:
    def __init__(self):
        self.시작 = time.perf_counter()

    def 경과(self):
        return time.perf_counter() - self.시작

    def 확인(self, 단계="", **_):
        if self.경과() > 시한초:
            raise TimeoutError(f"{단계}: {시한초}초 예산 초과")


def 진행(표지, **값):
    내용 = " ".join(f"{키}={값[키]}" for 키 in 값)
    print(f"[{표지}] {내용}", flush=True)


def 원자JSON쓰기(경로: Path, 내용):
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_suffix(경로.suffix + ".tmp")
    임시.write_text(json.dumps(내용, ensure_ascii=False, indent=2), encoding="utf-8")
    임시.replace(경로)


def 경로묶음(작업공간: Path):
    return {
        "card": 작업공간 / "GLIM3_335A_두닻문맥합류_독립성능카드.md",
        "code335p": 작업공간 / "GLIM3_335P_두닻문맥합류_직접발동정찰.py",
        "query": 작업공간 / "_glim3_335p_contract" / "glim3_335p_unlabeled_queries.json",
        "audit": 작업공간 / "_glim3_335p_contract" / "glim3_335p_contract_audit.json",
        "neighbors": 작업공간 / "_glim3_335p_contract" / "glim3_335p_raw_neighbors_csr.npz",
        "smoke335p": 작업공간 / "_glim3_335p_contract" / "glim3_335p_pipeline_smoke.json",
        "activation": 작업공간 / "_glim3_335p_contract" / "glim3_335p_activation_scout.json",
        "discovery": 작업공간 / "_glim3_335p_contract" / "glim3_335p_discovery_support.json",
        "graph10": 작업공간 / "_glim3_334p_local" / "glim3_334p_10m_cctc_csr.npz",
        "labels": 작업공간 / "_glim3_335p_sealed" / "glim3_335p_independent_labels.json",
    }


def 해시와영수증검증(경로들):
    대응 = {
        "card": "335A_card", "code335p": "335P_code", "query": "query_contract",
        "audit": "contract_audit", "neighbors": "raw_neighbors", "smoke335p": "335P_smoke",
        "activation": "335P_activation", "discovery": "335P_discovery", "graph10": "graph10_file",
    }
    빠짐 = [str(경로들[키]) for 키 in 대응 if not 경로들[키].is_file()]
    if 빠짐:
        raise RuntimeError(f"동결 파일 누락: {빠짐}")
    실제 = {키: 파일해시(경로들[키]) for 키 in 대응}
    불일치 = {키: (실제[키], 기대해시[대응[키]]) for 키 in 대응 if 실제[키] != 기대해시[대응[키]]}
    if 불일치:
        raise RuntimeError(f"동결 SHA-256 불일치: {불일치}")
    판정들 = {
        "audit": "GLIM3_335P_CONTRACT_PASS",
        "smoke335p": "GLIM3_335P_PIPELINE_SMOKE_PASS",
        "activation": "GLIM3_335P_LABEL_BLIND_ACTIVATION_PASS",
        "discovery": "GLIM3_335P_TWO_ANCHOR_DIRECT_ACTIVATION_PASS",
    }
    for 키, 판정 in 판정들.items():
        내용 = json.loads(경로들[키].read_text(encoding="utf-8"))
        if 내용.get("verdict") != 판정:
            raise RuntimeError(f"{키} 영수증이 PASS가 아니다")
        if 키 in ("smoke335p", "activation") and 내용.get("forbidden_335p_label_files_opened") is not False:
            raise RuntimeError(f"{키} 표지접근 감사 실패")
        if 키 == "discovery" and 내용.get("independent_labels_opened") is not False:
            raise RuntimeError("335P 발견판이 독립표지를 열었다")
    return 실제


def 무표지준비(args, 파일감사):
    시간 = 시계()
    작업공간 = Path(args.workspace).resolve()
    말뭉치 = Path(args.corpus)
    경로들 = 경로묶음(작업공간)
    현재해시 = 해시와영수증검증(경로들)
    m335 = 모듈읽기(경로들["code335p"], "glim3_335p_frozen_for_335a")
    자산경로, _공식결과, m334, m322, 자산해시 = m335.동결자산검증(
        작업공간, 말뭉치, 표지허용=False
    )
    낱말들 = m335.어휘읽기(자산경로["334P_vocabulary"], m322)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    질의, 계약감사 = m335.계약공개자료검증(
        경로들["query"], 경로들["audit"], 경로들["neighbors"], 자산해시
    )
    행들 = [행 for 행 in 질의["rows"] if 행["split"] == "독립"]
    분포 = collections.Counter(행["segment"] for 행 in 행들)
    if len(행들) != 196 or 분포 != {"기존": 98, "추가": 98}:
        raise RuntimeError(f"독립행 계약 불일치: n={len(행들)}, segments={dict(분포)}")
    if len({행["doc_hash"] for 행 in 행들}) != 196 or len({행["contract_id"] for 행 in 행들}) != 196:
        raise RuntimeError("독립행 문서/계약번호 중복")
    if any(len({int(행[키]) for 키 in ("a1", "a2", "d_a1", "d_a2")}) != 4 for 행 in 행들):
        raise RuntimeError("네 닻 주소가 서로 다르지 않다")

    큰그래프 = m335.장읽기(
        자산경로["334P_graph20_file"], m334, m335.예상해시["334P_graph20_structure"]
    )
    작은그래프 = m335.장읽기(경로들["graph10"], m334, 기대해시["graph10_structure"])
    원시csr = sparse.load_npz(경로들["neighbors"]).tocsr()
    원시csr.sum_duplicates()
    원시csr.data[:] = 1
    원시csr.sort_indices()
    원시csc = 원시csr.tocsc()
    원시csc.sort_indices()
    if 원시csr.shape != (어휘폭, 어휘폭):
        raise RuntimeError("원시이웃장 폭 불일치")

    빈도, 문서빈도, _시험문서, _훑기감사 = m334.자료와시험문서훑기(
        말뭉치, 낱말번호, 시간.확인, lambda *_인수, **_키워드: None
    )
    전역사전 = m334.전역사전들(빈도, 문서빈도, 큰그래프, 낱말들)
    if len(전역사전) != 9:
        raise RuntimeError("고정 전역사전 팔 수가 9가 아니다")

    캐시10, 캐시20 = {}, {}

    def 흐름(크기, 닻):
        닻 = int(닻)
        캐시, 그래프 = (캐시10, 작은그래프) if 크기 == 10 else (캐시20, 큰그래프)
        if 닻 not in 캐시:
            점수, _비용 = m334.전체점수(그래프, 닻)
            if 점수.dtype != np.int64 or 점수.shape != (어휘폭,) or np.any(점수 < 0):
                raise RuntimeError("CCTC 실제 자료형 계약 위반")
            캐시[닻] = 점수
        return 캐시[닻]

    상수10, 상수20 = m334.그래프상계상수(작은그래프), m334.그래프상계상수(큰그래프)
    최대상계 = 0
    차이 = collections.Counter()
    우주들 = {}
    for 번호, 행 in enumerate(행들, 1):
        시간.확인("label_free_preflight", row=번호)
        닻들 = tuple(int(행[키]) for 키 in ("a1", "a2", "d_a1", "d_a2"))
        a1, a2, d1, d2 = 닻들
        우주 = m335.공통우주(닻들, 원시csr, 원시csc, m334)
        if np.count_nonzero(우주) != int(행["common_universe_size"]) or np.count_nonzero(우주) < 20_000:
            raise RuntimeError("공통우주 계약 불일치")
        우주들[int(행["contract_id"])] = 우주
        f1, f2, fd1, fd2 = 흐름(20, a1), 흐름(20, a2), 흐름(20, d1), 흐름(20, d2)
        m20 = np.minimum(f1, f2)
        비교들 = {"S1": f1, "S2": f2, "D1": np.minimum(fd1, f2), "D2": np.minimum(f1, fd2)}
        for 이름, 대조 in 비교들.items():
            차이[이름] += int(not np.array_equal(m20[우주], 대조[우주]))
        for 닻 in 닻들:
            최대상계 = max(
                최대상계,
                m334.정수상계(작은그래프, 닻, 상수10),
                m334.정수상계(큰그래프, 닻, 상수20),
            )
    차이율 = {이름: 차이[이름] / len(행들) for 이름 in ("S1", "S2", "D1", "D2")}
    관문 = {
        "rows_exact": len(행들) == 196 and 분포 == {"기존": 98, "추가": 98},
        "int64_upper_bound": 최대상계 < (1 << 63),
        "all_four_score_vectors_differ": all(값 >= 0.50 for 값 in 차이율.values()),
        "labels_unopened": not any("335p_independent_labels" in 항["path"].lower() for 항 in 파일감사.읽기기록()),
    }
    return {
        "clock": 시간, "workspace": 작업공간, "paths": 경로들, "current_hashes": 현재해시,
        "m335": m335, "m334": m334, "m322": m322, "asset_paths": 자산경로,
        "asset_hashes": 자산해시, "words": 낱말들, "rows": 행들, "query": 질의,
        "contract_audit": 계약감사, "graph10": 작은그래프, "graph20": 큰그래프,
        "raw_csr": 원시csr, "raw_csc": 원시csc, "priors": 전역사전, "flow": 흐름,
        "universes": 우주들, "difference_rates": 차이율, "max_int64_bound": 최대상계,
        "prelabel_gates": 관문,
    }


def 초변성분(행들, 정답들, 추가키=None):
    부모 = {}

    def 찾기(x):
        부모.setdefault(x, x)
        while 부모[x] != x:
            부모[x] = 부모[부모[x]]
            x = 부모[x]
        return x

    def 합치기(a, b):
        ra, rb = 찾기(a), 찾기(b)
        if ra != rb:
            if ra > rb:
                ra, rb = rb, ra
            부모[rb] = ra

    for 행 in 행들:
        cid = int(행["contract_id"])
        값들 = [int(행["a1"]), int(행["a2"]), int(정답들[cid])]
        if 추가키 is not None:
            값들.append(int(행[추가키]))
        기준 = 값들[0]
        for 값 in 값들[1:]:
            합치기(기준, 값)
    뿌리번호, 결과 = {}, []
    for 행 in 행들:
        뿌리 = 찾기(int(행["a1"]))
        if 뿌리 not in 뿌리번호:
            뿌리번호[뿌리] = len(뿌리번호)
        결과.append(뿌리번호[뿌리])
    return 결과


def 분포감사(m334, 성분들, 마스크=None):
    if 마스크 is None:
        값 = 성분들
    else:
        값 = [성분들[i] for i in np.flatnonzero(np.asarray(마스크, dtype=bool))]
    return m334.성분분포감사(값)


def 붓구간(m334, 앞, 뒤, 성분들, 씨앗, 시간):
    return m334.끝점성분붓스트랩(앞, 뒤, 성분들, 씨앗, 붓스트랩횟수, 시간.확인)


def 문맥판정집계(m334, 지표, 구간들, 주성분, d1성분, d2성분, 사전이름들, 시간):
    """공식판과 연기시험이 함께 쓰는 단 하나의 문맥합류 판정식."""
    n = len(지표["M20"])
    절대CI = 붓구간(m334, 지표["M20"], [0.5] * n, 주성분, 붓스트랩씨앗, 시간)
    비교 = {}
    대조목록 = ["S1", "S2", "D1", "D2"] + list(사전이름들)
    for 이름 in 대조목록:
        성분 = d1성분 if 이름 == "D1" else (d2성분 if 이름 == "D2" else 주성분)
        CI = 붓구간(m334, 지표["M20"], 지표[이름], 성분, 붓스트랩씨앗, 시간)
        비교[이름] = {
            "auc": float(np.mean(지표[이름])),
            "delta_M20_minus_control": float(np.mean(np.asarray(지표["M20"]) - np.asarray(지표[이름]))),
            "component_ci95": CI,
        }
    구간단일방향 = {}
    for 구간 in ("기존", "추가"):
        색인 = [i for i, 값 in enumerate(구간들) if 값 == 구간]
        구간단일방향[구간] = {
            이름: (float(np.mean([지표["M20"][i] - 지표[이름][i] for i in 색인])) if 색인 else None)
            for 이름 in ("S1", "S2")
        }
    문맥관문 = {
        "absolute_auc": float(np.mean(지표["M20"])) >= 0.60 and 절대CI[0] is not None and 절대CI[0] > 0,
        "beats_S1": 비교["S1"]["delta_M20_minus_control"] >= 0.02 and 비교["S1"]["component_ci95"][0] is not None and 비교["S1"]["component_ci95"][0] > 0,
        "beats_S2": 비교["S2"]["delta_M20_minus_control"] >= 0.02 and 비교["S2"]["component_ci95"][0] is not None and 비교["S2"]["component_ci95"][0] > 0,
        "both_segments_nonnegative_vs_singles": all(
            구간단일방향[구간][이름] is not None and 구간단일방향[구간][이름] >= 0
            for 구간 in ("기존", "추가") for 이름 in ("S1", "S2")
        ),
        "beats_D1": 비교["D1"]["delta_M20_minus_control"] >= 0.02 and 비교["D1"]["component_ci95"][0] is not None and 비교["D1"]["component_ci95"][0] > 0,
        "beats_D2": 비교["D2"]["delta_M20_minus_control"] >= 0.02 and 비교["D2"]["component_ci95"][0] is not None and 비교["D2"]["component_ci95"][0] > 0,
        "beats_all_global_priors": all(
            비교[이름]["delta_M20_minus_control"] >= 0.05
            and 비교[이름]["component_ci95"][0] is not None
            and 비교[이름]["component_ci95"][0] > 0
            for 이름 in 사전이름들
        ),
    }
    판정 = "GLIM3_335A_CONTEXT_CONFLUENCE_PASS" if all(문맥관문.values()) else "GLIM3_335A_CONTEXT_CONFLUENCE_FAIL"
    return {
        "verdict": 판정, "main_auc": float(np.mean(지표["M20"])),
        "main_auc_ci_vs_0_5": 절대CI, "comparisons": 비교,
        "segment_single_anchor_deltas": 구간단일방향, "gates": 문맥관문,
    }


def 규모판정집계(m334, 지표, 결과행, 구간들, 주성분, 시간):
    """공식판과 연기시험이 함께 쓰는 단 하나의 규모 판정식."""
    n = len(결과행)
    공통 = np.asarray([
        행["metrics"]["M10"]["target_positive"] and 행["metrics"]["M20"]["target_positive"]
        for 행 in 결과행
    ], dtype=bool)
    공통감사 = {"전체": 분포감사(m334, 주성분, 공통)}
    for 구간 in ("기존", "추가"):
        공통감사[구간] = 분포감사(
            m334, 주성분, [공통[i] and 구간들[i] == 구간 for i in range(n)]
        )
    공통충분 = (
        공통감사["전체"]["query_count"] >= 96
        and all(공통감사[x]["query_count"] >= 48 for x in ("기존", "추가"))
        and 공통감사["전체"]["kish_effective_components"] >= 31
        and all(공통감사[x]["kish_effective_components"] >= 16 for x in ("기존", "추가"))
        and all(공통감사[x]["max_query_share"] <= 0.10 for x in ("전체", "기존", "추가"))
    )
    전체규모차 = float(np.mean(np.asarray(지표["M20"]) - np.asarray(지표["M10"])))
    전체규모CI = 붓구간(m334, 지표["M20"], 지표["M10"], 주성분, 붓스트랩씨앗, 시간)
    if 공통충분:
        색인 = np.flatnonzero(공통)
        공통20 = [지표["M20"][i] for i in 색인]
        공통10 = [지표["M10"][i] for i in 색인]
        공통성분 = [주성분[i] for i in 색인]
        공통CI = 붓구간(m334, 공통20, 공통10, 공통성분, 붓스트랩씨앗, 시간)
        공통차 = float(np.mean(np.asarray(공통20) - np.asarray(공통10)))
        구간공통차 = {}
        for 구간 in ("기존", "추가"):
            idx = [i for i in 색인 if 구간들[i] == 구간]
            구간공통차[구간] = float(np.mean([지표["M20"][i] - 지표["M10"][i] for i in idx]))
        규모통과 = 공통차 >= 0.02 and 공통CI[0] is not None and 공통CI[0] > 0 and all(값 >= 0 for 값 in 구간공통차.values())
        규모판정 = "GLIM3_335A_SCALE_PROMOTION_PASS" if 규모통과 else (
            "GLIM3_335A_NEW_COVERAGE_ONLY" if 전체규모차 > 0 else "GLIM3_335A_SCALE_PROMOTION_FAIL"
        )
    else:
        공통차, 공통CI, 구간공통차 = None, [None, None], {}
        규모판정 = "GLIM3_335A_NOT_TESTED_LOW_COMMON_SUPPORT"
    return {
        "verdict": 규모판정, "common_support_audit": 공통감사,
        "overall_delta_20_minus_10": 전체규모차, "overall_ci95": 전체규모CI,
        "common_support_delta": 공통차, "common_support_ci95": 공통CI,
        "common_support_segment_deltas": 구간공통차,
    }


def 연기시험(args):
    작업공간 = Path(args.workspace).resolve()
    출력 = Path(args.output)
    m335 = 모듈읽기(작업공간 / "GLIM3_335P_두닻문맥합류_직접발동정찰.py", "glim3_335p_audit_for_335a_smoke")
    with m335.열린파일감사() as 감사:
        상태 = 무표지준비(args, 감사)
        if not all(상태["prelabel_gates"].values()):
            raise RuntimeError(f"무표지 관문 실패: {상태['prelabel_gates']}")
        m334 = 상태["m334"]
        질의해시 = 파일해시(상태["paths"]["query"])
        행들 = sorted(
            상태["rows"],
            key=lambda 행: hashlib.sha256(
                f"335A-SMOKE|{행['doc_hash']}|{행['contract_id']}|{행['a1']}|{행['a2']}".encode("ascii")
            ).digest(),
        )[:16]
        불일치 = 0
        지표경로 = 0
        연기결과행 = []
        가짜정답들 = {}
        for 행 in 행들:
            닻들 = [int(행[키]) for 키 in ("a1", "a2", "d_a1", "d_a2")]
            빠름 = {}
            for 크기, 그래프 in ((10, 상태["graph10"]), (20, 상태["graph20"])):
                for 닻 in 닻들:
                    빠른 = 상태["flow"](크기, 닻)
                    느린 = m334.느린주력전체점수(그래프, 닻)
                    불일치 += int(not np.array_equal(빠른, 느린))
                    빠름[(크기, 닻)] = 빠른
            a1, a2, d1, d2 = 닻들
            팔 = {
                "M10": np.minimum(빠름[(10, a1)], 빠름[(10, a2)]),
                "M20": np.minimum(빠름[(20, a1)], 빠름[(20, a2)]),
                "S1": 빠름[(20, a1)], "S2": 빠름[(20, a2)],
                "D1": np.minimum(빠름[(20, d1)], 빠름[(20, a2)]),
                "D2": np.minimum(빠름[(20, a1)], 빠름[(20, d2)]),
            } | 상태["priors"]
            우주 = 상태["universes"][int(행["contract_id"])]
            후보 = np.flatnonzero(우주)
            해시 = hashlib.sha256(f"335A-FAKE|{질의해시}|{행['contract_id']}".encode("ascii")).digest()
            가짜 = int(후보[int.from_bytes(해시[:8], "big") % len(후보)])
            가짜정답들[int(행["contract_id"])] = 가짜
            행지표 = {}
            for 이름, 점수 in 팔.items():
                지표 = m334.한질의지표(점수, 가짜, 우주)
                지표경로 += int(0.0 <= 지표["auc"] <= 1.0 and 지표["rank"] >= 1.0)
                행지표[이름] = 지표
            연기결과행.append({"metrics": 행지표})

        # 공식 심판과 같은 성분·붓스트랩·공통지원·두 판정 경로를 가짜표적으로 걷는다.
        주성분 = 초변성분(행들, 가짜정답들)
        d1성분 = 초변성분(행들, 가짜정답들, "d_a1")
        d2성분 = 초변성분(행들, 가짜정답들, "d_a2")
        _분포경로 = [
            분포감사(m334, 주성분), 분포감사(m334, d1성분), 분포감사(m334, d2성분)
        ]
        연기auc = {
            이름: [행["metrics"][이름]["auc"] for 행 in 연기결과행]
            for 이름 in 연기결과행[0]["metrics"]
        }
        연기구간들 = [행["segment"] for 행 in 행들]
        _가짜문맥집계 = 문맥판정집계(
            m334, 연기auc, 연기구간들, 주성분, d1성분, d2성분,
            상태["priors"].keys(), 상태["clock"]
        )
        _가짜규모집계 = 규모판정집계(
            m334, 연기auc, 연기결과행, 연기구간들, 주성분, 상태["clock"]
        )
        읽은파일 = 감사.읽기기록()
    금지 = [항 for 항 in 읽은파일 if "335p_independent_labels" in 항["path"].lower() or "335p_discovery_labels" in 항["path"].lower()]
    종단판정경로 = (
        len(_분포경로) == 3
        and len(_가짜문맥집계["comparisons"]) == 13
        and _가짜문맥집계["verdict"].startswith("GLIM3_335A_CONTEXT_CONFLUENCE_")
        and _가짜규모집계["verdict"].startswith("GLIM3_335A_")
    )
    통과 = 불일치 == 0 and 지표경로 == 16 * 15 and 종단판정경로 and not 금지
    결과 = {
        "code_version": 코드버전,
        "code_sha256": 파일해시(Path(__file__)),
        "card_sha256": 기대해시["335A_card"],
        "verdict": "GLIM3_335A_PIPELINE_SMOKE_PASS" if 통과 else "GLIM3_335A_PIPELINE_SMOKE_INVALID",
        "rows": 16, "fast_slow_full_vector_mismatches": 불일치,
        "metric_paths_executed": 지표경로, "metric_values_suppressed": True,
        "component_bootstrap_and_two_verdict_paths_executed": 종단판정경로,
        "fake_endpoint_judgment_values_suppressed": True,
        "labels_opened": False, "forbidden_label_files_opened": bool(금지),
        "query_contract_sha256": 파일해시(상태["paths"]["query"]),
        "contract_audit_sha256": 파일해시(상태["paths"]["audit"]),
        "raw_neighbors_sha256": 파일해시(상태["paths"]["neighbors"]),
        "opened_files_read_audit": 읽은파일,
        "elapsed_seconds": 상태["clock"].경과(),
    }
    상태["m335"].원자JSON쓰기(출력, 결과)
    진행("VERDICT", verdict=결과["verdict"], elapsed=round(결과["elapsed_seconds"], 3))
    진행("RESULTS", path=출력)
    return 결과


def 독립표지한번열기(경로: Path):
    global 독립표지열림
    with 경로.open("rb") as 손잡이:
        원시 = 손잡이.read()
    독립표지열림 = True
    실제해시 = hashlib.sha256(원시).hexdigest()
    if 실제해시 != 기대해시["independent_labels"]:
        raise RuntimeError("독립표지 봉투 SHA-256 불일치")
    내용 = json.loads(원시.decode("utf-8"))
    return {int(키): int(값) for 키, 값 in 내용.get("answers", {}).items()}, 실제해시


def 독립성능(args):
    작업공간 = Path(args.workspace).resolve()
    출력 = Path(args.output)
    m335 = 모듈읽기(작업공간 / "GLIM3_335P_두닻문맥합류_직접발동정찰.py", "glim3_335p_audit_for_335a_perf")
    with m335.열린파일감사() as 감사:
        상태 = 무표지준비(args, 감사)
        시간, m334 = 상태["clock"], 상태["m334"]
        연기경로 = Path(args.pipeline_smoke_receipt)
        연기 = json.loads(연기경로.read_text(encoding="utf-8"))
        연기관문 = (
            연기.get("verdict") == "GLIM3_335A_PIPELINE_SMOKE_PASS"
            and 연기.get("code_sha256") == 파일해시(Path(__file__))
            and 연기.get("card_sha256") == 기대해시["335A_card"]
            and 연기.get("query_contract_sha256") == 파일해시(상태["paths"]["query"])
            and 연기.get("contract_audit_sha256") == 파일해시(상태["paths"]["audit"])
            and 연기.get("raw_neighbors_sha256") == 파일해시(상태["paths"]["neighbors"])
            and 연기.get("labels_opened") is False
        )
        상태["prelabel_gates"]["same_code_card_input_smoke"] = bool(연기관문)
        표지전읽기 = 감사.읽기기록()
        상태["prelabel_gates"]["independent_label_unopened_before_final_judge"] = not any(
            "335p_independent_labels" in 항["path"].lower() for 항 in 표지전읽기
        )
        if not all(상태["prelabel_gates"].values()):
            결과 = {
                "code_version": 코드버전, "code_sha256": 파일해시(Path(__file__)),
                "card_sha256": 기대해시["335A_card"], "verdict": "GLIM3_335A_NOT_TESTED_PRELABEL",
                "prelabel_gates": 상태["prelabel_gates"], "performance_opened": False,
                "independent_labels_opened": False, "elapsed_seconds": 시간.경과(),
            }
            m335.원자JSON쓰기(출력, 결과)
            진행("VERDICT", verdict=결과["verdict"])
            return 결과

        시간.확인("before_independent_label_open")
        정답들, 표지해시 = 독립표지한번열기(Path(args.independent_labels))
        행들 = 상태["rows"]
        계약번호 = {int(행["contract_id"]) for 행 in 행들}
        라벨계약 = set(정답들) == 계약번호 and len(정답들) == 196
        누출 = 우주밖 = 0
        for 행 in 행들:
            cid, t = int(행["contract_id"]), int(정답들[int(행["contract_id"])])
            우주 = 상태["universes"][cid]
            우주밖 += int(not bool(우주[t]))
            for 키 in ("a1", "a2", "d_a1", "d_a2"):
                a = int(행[키])
                누출 += int(bool(상태["raw_csr"][a, t])) + int(bool(상태["raw_csr"][t, a]))
        주성분 = 초변성분(행들, 정답들)
        d1성분 = 초변성분(행들, 정답들, "d_a1")
        d2성분 = 초변성분(행들, 정답들, "d_a2")
        구간들 = [행["segment"] for 행 in 행들]
        성분묶음 = {"main": 주성분, "D1": d1성분, "D2": d2성분}
        전체분포 = {이름: 분포감사(m334, 성분) for 이름, 성분 in 성분묶음.items()}
        구간분포 = {이름: {} for 이름 in 성분묶음}
        for 이름, 성분 in 성분묶음.items():
            for 구간 in ("기존", "추가"):
                마스크 = [값 == 구간 for 값 in 구간들]
                구간분포[이름][구간] = 분포감사(m334, 성분, 마스크)
        다양성 = {
            "label_contract_exact": 라벨계약,
            "target_inside_universe": 우주밖 == 0,
            "direct_pair_leaks_zero": 누출 == 0,
            "component_count_all_arms": all(
                전체분포[이름]["component_count"] >= 64
                and all(구간분포[이름][x]["component_count"] >= 32 for x in ("기존", "추가"))
                for 이름 in 성분묶음
            ),
            "kish_all_arms": all(
                전체분포[이름]["kish_effective_components"] >= 60
                and all(구간분포[이름][x]["kish_effective_components"] >= 30 for x in ("기존", "추가"))
                for 이름 in 성분묶음
            ),
            "max_share_all_arms": all(
                전체분포[이름]["max_query_share"] <= 0.10
                and all(구간분포[이름][x]["max_query_share"] <= 0.10 for x in ("기존", "추가"))
                for 이름 in 성분묶음
            ),
        }
        if not all(다양성.values()):
            결과 = {
                "code_version": 코드버전, "code_sha256": 파일해시(Path(__file__)),
                "card_sha256": 기대해시["335A_card"], "verdict": "GLIM3_335A_NOT_TESTED_LOW_DIVERSITY",
                "prelabel_gates": 상태["prelabel_gates"], "diversity_gates": 다양성,
                "component_audit": {"overall_by_arm": 전체분포, "segments_by_arm": 구간분포},
                "performance_opened": False, "independent_labels_opened": True,
                "independent_labels_sha256": 표지해시, "elapsed_seconds": 시간.경과(),
            }
            m335.원자JSON쓰기(출력, 결과)
            진행("VERDICT", verdict=결과["verdict"])
            return 결과

        결과행 = []
        for 번호, 행 in enumerate(행들, 1):
            시간.확인("independent_performance", row=번호)
            cid, t = int(행["contract_id"]), int(정답들[int(행["contract_id"])])
            a1, a2, d1, d2 = (int(행[키]) for 키 in ("a1", "a2", "d_a1", "d_a2"))
            f10a1, f10a2 = 상태["flow"](10, a1), 상태["flow"](10, a2)
            f20a1, f20a2 = 상태["flow"](20, a1), 상태["flow"](20, a2)
            팔 = {
                "M10": np.minimum(f10a1, f10a2), "M20": np.minimum(f20a1, f20a2),
                "S1": f20a1, "S2": f20a2,
                "D1": np.minimum(상태["flow"](20, d1), f20a2),
                "D2": np.minimum(f20a1, 상태["flow"](20, d2)),
            } | 상태["priors"]
            우주 = 상태["universes"][cid]
            결과행.append({
                "contract_id": cid, "segment": 행["segment"], "a1": a1, "a2": a2,
                "d_a1": d1, "d_a2": d2, "target": t,
                "metrics": {이름: m334.한질의지표(점수, t, 우주) for 이름, 점수 in 팔.items()},
            })

        이름들 = list(결과행[0]["metrics"])
        지표 = {이름: [행["metrics"][이름]["auc"] for 행 in 결과행] for 이름 in 이름들}
        주성분 = 초변성분(행들, 정답들)
        d1성분 = 초변성분(행들, 정답들, "d_a1")
        d2성분 = 초변성분(행들, 정답들, "d_a2")
        문맥집계 = 문맥판정집계(
            m334, 지표, 구간들, 주성분, d1성분, d2성분, 상태["priors"].keys(), 시간
        )
        규모집계 = 규모판정집계(m334, 지표, 결과행, 구간들, 주성분, 시간)
        문맥판정 = 문맥집계["verdict"]
        규모판정 = 규모집계["verdict"]

        진단 = {
            이름: {
                "auc": float(np.mean([행["metrics"][이름]["auc"] for 행 in 결과행])),
                "mrr": float(np.mean([행["metrics"][이름]["mrr"] for 행 in 결과행])),
                "top_hits": {f"top{k}": float(np.mean([행["metrics"][이름][f"top{k}"] for 행 in 결과행])) for k in (1, 10, 100, 1000)},
                "target_activation": float(np.mean([행["metrics"][이름]["target_positive"] for 행 in 결과행])),
            }
            for 이름 in ("M10", "M20", "S1", "S2", "D1", "D2")
        }
        읽은파일 = 감사.읽기기록()

    결과 = {
        "code_version": 코드버전, "code_sha256": 파일해시(Path(__file__)),
        "card_sha256": 기대해시["335A_card"],
        "verdicts": {"context_confluence": 문맥판정, "scale_promotion": 규모판정},
        "prelabel_gates": 상태["prelabel_gates"], "diversity_gates": 다양성,
        "component_audit": {"overall_by_arm": 전체분포, "segments_by_arm": 구간분포, "common_support": 규모집계["common_support_audit"]},
        "performance_opened": True, "independent_labels_opened": True,
        "independent_labels_sha256": 표지해시, "query_count": 196,
        "main_auc": 문맥집계["main_auc"],
        "main_auc_ci_vs_0_5": 문맥집계["main_auc_ci_vs_0_5"], "context_gates": 문맥집계["gates"],
        "comparisons": 문맥집계["comparisons"], "segment_single_anchor_deltas": 문맥집계["segment_single_anchor_deltas"],
        "scale": {
            "overall_delta_20_minus_10": 규모집계["overall_delta_20_minus_10"], "overall_ci95": 규모집계["overall_ci95"],
            "common_support_delta": 규모집계["common_support_delta"], "common_support_ci95": 규모집계["common_support_ci95"],
            "common_support_segment_deltas": 규모집계["common_support_segment_deltas"],
        },
        "diagnostics": 진단,
        "opened_files_read_audit": 읽은파일,
        "elapsed_seconds": 시간.경과(),
        "claim_boundary": "독립 196행의 전체어휘 문맥합류와 10MB→20MB 규모축만 판정했다.",
    }
    m335.원자JSON쓰기(출력, 결과)
    진행("VERDICT", context=문맥판정, scale=규모판정, elapsed=round(결과["elapsed_seconds"], 3))
    진행("RESULTS", path=출력)
    return 결과


def 명령행():
    파서 = argparse.ArgumentParser()
    모드 = 파서.add_mutually_exclusive_group(required=True)
    모드.add_argument("--pipeline-smoke", action="store_true")
    모드.add_argument("--run-independent-performance", action="store_true")
    파서.add_argument("--workspace", default=".")
    파서.add_argument("--corpus", default=str(기본말뭉치))
    파서.add_argument("--pipeline-smoke-receipt", default="_glim3_335a_local/glim3_335a_pipeline_smoke.json")
    파서.add_argument("--independent-labels", default=None)
    파서.add_argument("--output", default=None)
    args = 파서.parse_args()
    if args.pipeline_smoke:
        if args.independent_labels is not None:
            파서.error("연기시험은 독립표지 인수를 받을 수 없다")
        args.output = args.output or "_glim3_335a_local/glim3_335a_pipeline_smoke.json"
    else:
        if args.independent_labels is None:
            파서.error("공식 성능판에는 --independent-labels가 필요하다")
        args.output = args.output or "_glim3_335a_local/glim3_335a_independent_results.json"
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    return args


def main():
    args = 명령행()
    시작 = time.perf_counter()
    try:
        return 연기시험(args) if args.pipeline_smoke else 독립성능(args)
    except TimeoutError as 오류:
        결과 = {
            "code_version": 코드버전,
            "code_sha256": 파일해시(Path(__file__)),
            "card_sha256": 기대해시["335A_card"],
            "verdict": "GLIM3_335A_NOT_TESTED_BUDGET",
            "independent_labels_opened": bool(독립표지열림),
            "performance_completed": False,
            "timeout_stage": str(오류),
            "elapsed_seconds": time.perf_counter() - 시작,
            "rerun_forbidden_without_new_card": bool(독립표지열림),
        }
        원자JSON쓰기(Path(args.output), 결과)
        진행("VERDICT", verdict=결과["verdict"], labels_opened=결과["independent_labels_opened"])
        진행("RESULTS", path=args.output)
        return 결과


if __name__ == "__main__":
    main()
