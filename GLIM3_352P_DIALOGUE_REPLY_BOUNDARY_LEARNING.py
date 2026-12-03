#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 352P — 화자교대 발화경계에서 화답 낱말연결을 국소 학습한다."""

from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import time
from typing import Any
import zipfile

import ijson
import numpy as np
from scipy import sparse


코드버전 = "GLIM3_352P_DIALOGUE_REPLY_BOUNDARY_LEARNING_V1"
자료경로 = Path(r"D:\COPURS_말뭉치\NIKL_EC_2022_v1.0_JSON.zip")
자료멤버 = "MXEC2202210100.json"
카드경로 = Path("GLIM3_352P_화답경계_연결학습_1퍼센트직접판카드.md")
결과경로 = Path("_glim3_352p_local/glim3_352p_dialogue_reply_boundary_results.json")
표본나머지 = 0
표본법 = 100
개발법 = 5
질의상한 = 256
문서당질의상한 = 4
최소학습빈도 = 4
뒤섞기씨앗들 = (352_201, 352_202, 352_203)
붓스트랩횟수 = 5_000
시간상한초 = 600.0
메모리상한 = 3 * 1024**3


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


def 해시정수(문자열: str) -> int:
    return int.from_bytes(hashlib.sha256(문자열.encode("utf-8")).digest()[:8], "big")


def 한글낱말번호들(문장: str, 낱말번호: dict[str, int]) -> list[int]:
    결과 = []
    for 토막 in str(문장).split():
        낱말 = "".join(글자 for 글자 in 토막 if "가" <= 글자 <= "힣")
        번호 = 낱말번호.get(낱말)
        if 번호 is not None:
            결과.append(int(번호))
    return 결과


def 고유순서(값들: list[int]) -> tuple[int, ...]:
    본것 = set()
    결과 = []
    for 값 in 값들:
        if 값 not in 본것:
            본것.add(값)
            결과.append(int(값))
    return tuple(결과)


def 자료훑기(낱말번호: dict[str, int], 폭: int):
    """전체 zip은 스트림으로 읽되 문서 SHA 1%만 학습·개발에 사용한다."""
    시작 = time.perf_counter()
    학습빈도: collections.Counter[int] = collections.Counter()
    화답쌍들: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    개발쌍들: list[dict[str, Any]] = []
    문장인접: collections.Counter[int] = collections.Counter()
    감사: collections.Counter[str] = collections.Counter()
    학습문서 = set()
    개발문서 = set()

    with zipfile.ZipFile(자료경로) as 압축:
        with 압축.open(자료멤버) as 손잡이:
            for 문서 in ijson.items(손잡이, "document.item"):
                감사["전체문서"] += 1
                문서ID = str(문서.get("id", ""))
                if 해시정수(f"352P|sample|{문서ID}") % 표본법 != 표본나머지:
                    continue
                감사["표본문서"] += 1
                개발 = 해시정수(f"352P|split|{문서ID}") % 개발법 == 0
                (개발문서 if 개발 else 학습문서).add(문서ID)
                발화들 = []
                for 순번, 발화 in enumerate(문서.get("utterance", [])):
                    감사["표본발화"] += 1
                    문장 = 발화.get("corrected_form") or 발화.get("form", "")
                    번호열 = 한글낱말번호들(문장, 낱말번호)
                    if not 번호열:
                        continue
                    화자 = str(발화.get("speaker_id", ""))
                    if not 화자:
                        continue
                    발화들.append((순번, 화자, 번호열, 고유순서(번호열)))
                    if not 개발:
                        학습빈도.update(번호열)
                        for 앞, 뒤 in zip(번호열, 번호열[1:]):
                            문장인접[int(앞) * 폭 + int(뒤)] += 1
                감사["유효발화"] += len(발화들)
                for 앞, 뒤 in zip(발화들, 발화들[1:]):
                    if 앞[1] == 뒤[1]:
                        감사["같은화자연속"] += 1
                        continue
                    감사["화자교대쌍"] += 1
                    if 개발:
                        개발쌍들.append({
                            "document": 문서ID,
                            "ordinal": int(뒤[0]),
                            "source": 앞[3],
                            "target_words": 뒤[3],
                        })
                    else:
                        화답쌍들.append((앞[3], 뒤[3]))

    감사["학습문서"] = len(학습문서)
    감사["개발문서"] = len(개발문서)
    감사["학습화답쌍"] = len(화답쌍들)
    감사["개발화답쌍"] = len(개발쌍들)
    감사["문서겹침"] = len(학습문서 & 개발문서)
    감사["scan_seconds"] = time.perf_counter() - 시작
    return 학습빈도, 화답쌍들, 개발쌍들, 문장인접, dict(감사)


def 화답생횟수(쌍들, 폭: int, 목표배선=None):
    횟수: collections.Counter[int] = collections.Counter()
    for 번호, (앞, 뒤) in enumerate(쌍들):
        실제뒤 = 쌍들[int(목표배선[번호])][1] if 목표배선 is not None else 뒤
        for 출발 in 앞:
            for 도착 in 실제뒤:
                횟수[int(출발) * 폭 + int(도착)] += 1
    return 횟수


def 화답뒤섞기(쌍들, 씨앗: int):
    묶음: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    for 번호, (앞, 뒤) in enumerate(쌍들):
        묶음[(len(앞).bit_length(), len(뒤).bit_length())].append(번호)
    배선 = list(range(len(쌍들)))
    난수 = random.Random(int(씨앗))
    이동가능 = set()
    단독 = 0
    for 열쇠 in sorted(묶음):
        구성원 = sorted(묶음[열쇠])
        if len(구성원) < 2:
            단독 += len(구성원)
            continue
        난수.shuffle(구성원)
        for 위치, 번호 in enumerate(구성원):
            배선[번호] = 구성원[(위치 + 1) % len(구성원)]
            이동가능.add(번호)
    원본목표 = sorted(tuple(뒤) for _앞, 뒤 in 쌍들)
    이동목표 = sorted(tuple(쌍들[배선[i]][1]) for i in range(len(쌍들)))
    감사 = {
        "seed": int(씨앗),
        "pairs": len(쌍들),
        "bins": len(묶음),
        "movable_pairs": len(이동가능),
        "singleton_pairs": 단독,
        "movable_fixed_points": sum(배선[i] == i for i in 이동가능),
        "target_utterance_multiset_exact": 원본목표 == 이동목표,
    }
    return 배선, 감사


def 본쌍목표들(횟수, 폭: int):
    결과: dict[int, set[int]] = collections.defaultdict(set)
    for 열쇠 in 횟수:
        앞, 뒤 = divmod(int(열쇠), 폭)
        결과[앞].add(뒤)
    return 결과


def 질의만들기(개발쌍들, 학습빈도, 본목표, 폭: int, 정답포함: bool):
    적격 = np.asarray(
        sorted(낱말 for 낱말, 횟수 in 학습빈도.items() if int(횟수) >= 최소학습빈도),
        dtype=np.int32,
    )
    적격집합 = set(int(x) for x in 적격)
    문서별: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    봉투 = hashlib.sha256()
    누출 = 후보중복 = 0
    후보우주크기 = []
    for 행 in 개발쌍들:
        출발들 = tuple(int(x) for x in 행["source"] if int(x) in 적격집합)
        if not 출발들:
            continue
        막힘 = set(출발들)
        for 출발 in 출발들:
            막힘.update(본목표.get(출발, ()))
        정답후보 = [
            int(x) for x in 행["target_words"]
            if int(x) in 적격집합 and int(x) not in 막힘
        ]
        if not 정답후보:
            continue
        정답 = min(
            정답후보,
            key=lambda x: (해시정수(f"352P|target|{행['document']}|{행['ordinal']}|{x}"), x),
        )
        후보들 = np.asarray([int(x) for x in 적격 if int(x) not in 막힘], dtype=np.int32)
        # 후보우주는 카드대로 조건을 만족하는 전체어휘다. 그 크기에 별도 사후
        # 문턱을 두지 않는다. 정답 외 비교후보 하나만 있으면 AUC가 정의된다.
        if len(후보들) < 2 or 정답 not in set(int(x) for x in 후보들):
            continue
        질의ID = f"{행['document']}|{행['ordinal']}"
        봉투.update(f"{질의ID}|{정답}\n".encode("utf-8"))
        항목 = {
            "query_id": 질의ID,
            "document": 행["document"],
            "ordinal": int(행["ordinal"]),
            "source": 출발들,
            "candidates": 후보들,
            "selection_key": 해시정수(f"352P|query|{질의ID}"),
        }
        if 정답포함:
            항목["target"] = int(정답)
        문서별[행["document"]].append(항목)
        후보우주크기.append(len(후보들))
        후보중복 += int(len(후보들) != len(np.unique(후보들)))
        누출 += sum(int(정답) in 본목표.get(출발, ()) for 출발 in 출발들)

    고른것 = []
    for 문서 in sorted(문서별):
        행들 = sorted(문서별[문서], key=lambda x: (x["selection_key"], x["query_id"]))
        고른것.extend(행들[:문서당질의상한])
    고른것.sort(key=lambda x: (x["selection_key"], x["query_id"]))
    고른것 = 고른것[:질의상한]

    # 봉투는 실제 선택된 질의만 다시 만든다.
    최종봉투 = hashlib.sha256()
    if 정답포함:
        for 행 in 고른것:
            최종봉투.update(f"{행['query_id']}|{행['target']}\n".encode("utf-8"))
    else:
        # 정답 없는 호출도 동일 SHA를 만들기 위해 선택행의 정답만 원시행에서 재계산한다.
        정답표 = {}
        for 행 in 개발쌍들:
            qid = f"{행['document']}|{행['ordinal']}"
            if qid not in {x["query_id"] for x in 고른것}:
                continue
            출발들 = tuple(int(x) for x in 행["source"] if int(x) in 적격집합)
            막힘 = set(출발들)
            for 출발 in 출발들:
                막힘.update(본목표.get(출발, ()))
            정답후보 = [int(x) for x in 행["target_words"] if int(x) in 적격집합 and int(x) not in 막힘]
            정답표[qid] = min(
                정답후보,
                key=lambda x: (해시정수(f"352P|target|{행['document']}|{행['ordinal']}|{x}"), x),
            )
        for 행 in 고른것:
            최종봉투.update(f"{행['query_id']}|{정답표[행['query_id']]}\n".encode("utf-8"))

    감사 = {
        "eligible_vocabulary": len(적격),
        "queries": len(고른것),
        "documents": len({행["document"] for 행 in 고른것}),
        "candidate_universe_min": min((len(행["candidates"]) for 행 in 고른것), default=0),
        "candidate_universe_mean": float(np.mean([len(행["candidates"]) for 행 in 고른것])) if 고른것 else 0.0,
        "candidate_duplicates": 후보중복,
        "selected_target_direct_leaks": 누출,
        "envelope_sha256": 최종봉투.hexdigest(),
    }
    return 고른것, 감사


def 문맥CCTC점수(C, 출발들: tuple[int, ...]):
    첫흐름 = sparse.csr_matrix(C[np.asarray(출발들, dtype=np.int32), :].sum(axis=0))
    대여흐름 = first = 첫흐름 @ C.T
    점수 = (대여흐름 @ C).toarray().ravel().astype(np.int64, copy=False)
    if np.any(점수 < 0):
        raise OverflowError("화답 CCTC int64 범위초과")
    return 점수


def 안정순위(점수: np.ndarray, 후보들: np.ndarray):
    순서 = np.lexsort((후보들.astype(np.int64), -점수.astype(np.int64)))
    순위 = np.empty(len(후보들), dtype=np.int32)
    순위[순서] = np.arange(len(후보들), dtype=np.int32)
    return 순위


def AUC와상위100(점수: np.ndarray, 후보들: np.ndarray, 정답: int):
    자리 = int(np.searchsorted(후보들, 정답))
    if 자리 >= len(후보들) or int(후보들[자리]) != int(정답):
        raise AssertionError("정답이 후보우주에 없음")
    정답점수 = int(점수[자리])
    다른 = np.delete(점수, 자리)
    아래 = int(np.sum(다른 < 정답점수))
    동점 = int(np.sum(다른 == 정답점수))
    AUC = (아래 + 0.5 * 동점) / len(다른) if len(다른) else 1.0
    위 = int(np.sum(다른 > 정답점수))
    top100 = 0.0 if 위 >= 100 else min(1.0, (100 - 위) / (동점 + 1))
    return float(AUC), float(top100), 정답점수


def 문서붓스트랩차이(앞, 뒤, 문서들, 씨앗: int):
    묶음: dict[str, list[int]] = collections.defaultdict(list)
    for 번호, 문서 in enumerate(문서들):
        묶음[str(문서)].append(번호)
    열쇠들 = sorted(묶음)
    난수 = random.Random(int(씨앗))
    값들 = []
    for _ in range(붓스트랩횟수):
        뽑은문서 = [열쇠들[난수.randrange(len(열쇠들))] for _ in 열쇠들]
        번호들 = [i for 문서 in 뽑은문서 for i in 묶음[문서]]
        값들.append(sum(앞[i] - 뒤[i] for i in 번호들) / len(번호들))
    값들.sort()
    return [값들[int(0.025 * len(값들))], 값들[int(0.975 * len(값들))]]


def 실행():
    전체시작 = time.perf_counter()
    모듈323 = 모듈읽기("GLIM3_323A_TOP32_INDEPENDENT_PROMOTION_COLAB.py", "g323_352")
    모듈331 = 모듈읽기("GLIM3_331Q_ADIOS_CONTEXT_SUBSTITUTION_COST_SCOUT.py", "g331_352")
    낱말들, 주소들, _기존그래프, 자산 = 모듈323.저장자산읽기(모듈323.로컬322)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    폭 = len(낱말들)
    학습빈도, 화답쌍들, 개발쌍들, 문장인접, 훑기 = 자료훑기(낱말번호, 폭)
    화답횟수 = 화답생횟수(화답쌍들, 폭)
    본목표 = 본쌍목표들(화답횟수, 폭)
    무표지질의, 질의감사 = 질의만들기(개발쌍들, 학습빈도, 본목표, 폭, False)

    R = 모듈331.양의PPMI_CSR(화답횟수, 폭)
    A = 모듈331.양의PPMI_CSR(문장인접, 폭)
    대조행렬들 = []
    대조감사 = []
    for 씨앗 in 뒤섞기씨앗들:
        배선, 감사 = 화답뒤섞기(화답쌍들, 씨앗)
        대조횟수 = 화답생횟수(화답쌍들, 폭, 배선)
        대조행렬들.append(모듈331.양의PPMI_CSR(대조횟수, 폭))
        대조감사.append(감사)

    점수행들 = []
    비영 = 0
    차이율들 = [[], [], []]
    for 번호, 질의 in enumerate(무표지질의):
        후보들 = 질의["candidates"]
        주력전체 = 문맥CCTC점수(R, 질의["source"])
        일반전체 = 문맥CCTC점수(A, 질의["source"])
        주력 = 주력전체[후보들]
        일반 = 일반전체[후보들]
        대조점수들 = []
        주력순위 = 안정순위(주력, 후보들)
        비영 += int(np.any(주력 > 0))
        for 대조번호, 대조행렬 in enumerate(대조행렬들):
            점수 = 문맥CCTC점수(대조행렬, 질의["source"])[후보들]
            대조점수들.append(점수)
            대조순위 = 안정순위(점수, 후보들)
            차이율들[대조번호].append(float(np.mean(주력순위 != 대조순위)))
        점수행들.append({"main": 주력, "adjacency": 일반, "controls": 대조점수들})
        if (번호 + 1) % 64 == 0:
            진행("SCORE", rows=번호 + 1, elapsed=round(time.perf_counter() - 전체시작, 2))

    주소오류 = sum(모듈323.주소복원(주소) != 낱말 for 주소, 낱말 in zip(주소들, 낱말들))
    주소충돌 = len(주소들) - len(set(주소들))
    직접관문 = {
        "sample_documents_ge_150": 훑기["표본문서"] >= 150,
        "train_switch_pairs_ge_2000": 훑기["학습화답쌍"] >= 2_000,
        "queries_ge_128": 질의감사["queries"] >= 128,
        "query_documents_ge_30": 질의감사["documents"] >= 30,
        "positive_reply_edges_ge_30000": int(R.nnz) >= 30_000,
        "derangement_contract": all(
            x["movable_fixed_points"] == 0 and x["target_utterance_multiset_exact"]
            for x in 대조감사
        ),
        "integrity_zero": (
            훑기["문서겹침"] == 0 and 질의감사["candidate_duplicates"] == 0
            and 질의감사["selected_target_direct_leaks"] == 0
            and 주소오류 == 0 and 주소충돌 == 0
        ),
        "main_nonzero_query_rate_ge_080": 비영 / len(무표지질의) >= 0.80 if 무표지질의 else False,
        "rank_difference_each_control_ge_080": all(
            float(np.mean(값들)) >= 0.80 for 값들 in 차이율들
        ),
    }
    직접경과 = time.perf_counter() - 전체시작
    자원관문 = 직접경과 <= 시간상한초 and 현재메모리() <= 메모리상한
    직접통과 = all(직접관문.values()) and 자원관문

    결과 = {
        "code_version": 코드버전,
        "source": {
            "corpus": str(자료경로),
            "corpus_sha256": 파일해시(자료경로),
            "member": 자료멤버,
            "code_sha256": 파일해시(Path(__file__)),
            "card_sha256": 파일해시(카드경로),
            "vocabulary_sha256": 자산.get("vocabulary_sha256"),
        },
        "configuration": {
            "document_sample_modulus": 표본법,
            "document_sample_remainder": 표본나머지,
            "development_fraction": 1 / 개발법,
            "query_limit": 질의상한,
            "queries_per_document_limit": 문서당질의상한,
            "minimum_training_frequency": 최소학습빈도,
            "backprop_used": False,
            "external_pretrained_used": False,
        },
        "scan": 훑기,
        "graphs": {
            "raw_reply_pairs": len(화답횟수),
            "positive_reply_edges": int(R.nnz),
            "positive_sentence_adjacency_edges": int(A.nnz),
            "deranged_positive_edges": [int(x.nnz) for x in 대조행렬들],
        },
        "queries": 질의감사,
        "integrity": {
            "address_roundtrip_mismatches": 주소오류,
            "address_collisions": 주소충돌,
        },
        "direct": {
            "main_nonzero_query_rate": 비영 / len(무표지질의) if 무표지질의 else 0.0,
            "rank_difference_vs_controls": [float(np.mean(x)) if x else 0.0 for x in 차이율들],
            "derangements": 대조감사,
            "gates": 직접관문,
            "resource_gate": 자원관문,
        },
        "performance": None,
        "answer_reads_after_direct_gate": 0,
    }

    if not 직접통과:
        결과["verdict"] = "GLIM3_352P_DIALOGUE_REPLY_NO_SCORE_DIRECT"
    else:
        라벨질의, 라벨감사 = 질의만들기(개발쌍들, 학습빈도, 본목표, 폭, True)
        if 라벨감사["envelope_sha256"] != 질의감사["envelope_sha256"]:
            raise RuntimeError("정답 개봉 envelope SHA 불일치")
        if [x["query_id"] for x in 라벨질의] != [x["query_id"] for x in 무표지질의]:
            raise RuntimeError("정답 개봉 질의순서 불일치")

        이름들 = ["main", "adjacency", *[f"deranged_{s}" for s in 뒤섞기씨앗들],
               "frequency", "shorter", "longer", "address", "reverse_address"]
        AUC = {이름: [] for 이름 in 이름들}
        TOP = {이름: [] for 이름 in 이름들}
        목표양수 = 0
        문서들 = []
        주소정수 = np.asarray([int.from_bytes(주소[:8], "little") for 주소 in 주소들], dtype=np.uint64)
        빈도배열 = np.asarray([int(학습빈도.get(i, 0)) for i in range(폭)], dtype=np.int64)
        길이배열 = np.asarray([len(w) for w in 낱말들], dtype=np.int32)
        for 번호, 질의 in enumerate(라벨질의):
            후보들 = 질의["candidates"]
            정답 = int(질의["target"])
            행점수 = {
                "main": 점수행들[번호]["main"],
                "adjacency": 점수행들[번호]["adjacency"],
                **{f"deranged_{씨앗}": 점수행들[번호]["controls"][i]
                   for i, 씨앗 in enumerate(뒤섞기씨앗들)},
                "frequency": 빈도배열[후보들],
                "shorter": -길이배열[후보들].astype(np.int64),
                "longer": 길이배열[후보들].astype(np.int64),
                "address": 주소정수[후보들],
                "reverse_address": np.iinfo(np.uint64).max - 주소정수[후보들],
            }
            for 이름, 점수 in 행점수.items():
                auc, top, 정답점수 = AUC와상위100(np.asarray(점수), 후보들, 정답)
                AUC[이름].append(auc)
                TOP[이름].append(top)
                if 이름 == "main":
                    목표양수 += int(정답점수 > 0)
            문서들.append(질의["document"])

        평균AUC = {이름: float(np.mean(값)) for 이름, 값 in AUC.items()}
        평균TOP = {이름: float(np.mean(값)) for 이름, 값 in TOP.items()}
        의미대조 = ["adjacency", *[f"deranged_{s}" for s in 뒤섞기씨앗들]]
        후보대조 = ["frequency", "shorter", "longer", "address", "reverse_address"]
        최강뒤섞기 = max([f"deranged_{s}" for s in 뒤섞기씨앗들], key=평균AUC.get)
        최강후보 = max(후보대조, key=평균AUC.get)
        뒤섞기구간 = 문서붓스트랩차이(AUC["main"], AUC[최강뒤섞기], 문서들, 352_401)
        인접구간 = 문서붓스트랩차이(AUC["main"], AUC["adjacency"], 문서들, 352_402)
        후보구간 = 문서붓스트랩차이(AUC["main"], AUC[최강후보], 문서들, 352_403)
        성능관문 = {
            "main_auc_ge_065": 평균AUC["main"] >= 0.65,
            "main_minus_deranged_ge_005_and_low_gt_0": (
                평균AUC["main"] - 평균AUC[최강뒤섞기] >= 0.05 and 뒤섞기구간[0] > 0
            ),
            "main_minus_adjacency_ge_003_and_low_gt_0": (
                평균AUC["main"] - 평균AUC["adjacency"] >= 0.03 and 인접구간[0] > 0
            ),
            "main_minus_candidate_ge_005_and_low_gt_0": (
                평균AUC["main"] - 평균AUC[최강후보] >= 0.05 and 후보구간[0] > 0
            ),
            "top100_main_minus_all_controls_ge_002": all(
                평균TOP["main"] - 평균TOP[이름] >= 0.02
                for 이름 in [최강뒤섞기, "adjacency", 최강후보]
            ),
            "target_positive_rate_ge_050": 목표양수 / len(라벨질의) >= 0.50,
        }
        결과["performance"] = {
            "queries": len(라벨질의),
            "document_groups": len(set(문서들)),
            "auc": 평균AUC,
            "top100_expected_recall": 평균TOP,
            "strongest_deranged": 최강뒤섞기,
            "strongest_candidate_only": 최강후보,
            "main_minus_deranged_ci95": 뒤섞기구간,
            "main_minus_adjacency_ci95": 인접구간,
            "main_minus_candidate_ci95": 후보구간,
            "target_positive_rate": 목표양수 / len(라벨질의),
            "gates": 성능관문,
        }
        결과["answer_reads_after_direct_gate"] = len(라벨질의)
        결과["verdict"] = (
            "GLIM3_352P_DIALOGUE_REPLY_BOUNDARY_PASS"
            if all(성능관문.values()) else "GLIM3_352P_DIALOGUE_REPLY_BOUNDARY_FAIL"
        )

    결과["elapsed_seconds"] = time.perf_counter() - 전체시작
    결과["rss_bytes"] = 현재메모리()
    결과["stop_reason"] = "completed" if 결과["elapsed_seconds"] <= 시간상한초 else "budget-limited"
    결과["claim_boundary"] = (
        "화자차례가 주어진 1% 일상대화의 화답관계 개발판이며 일반 문서·자유생성·BPC·"
        "원문 화자추론·packed-XNOR 증거가 아니다."
    )
    원자JSON(결과, 결과경로)
    진행("VERDICT", verdict=결과["verdict"], elapsed=round(결과["elapsed_seconds"], 3), path=결과경로)
    return 결과


if __name__ == "__main__":
    실행()
