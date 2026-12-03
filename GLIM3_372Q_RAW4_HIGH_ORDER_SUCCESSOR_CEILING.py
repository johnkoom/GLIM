#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 372Q — raw4 관계서명의 자연 고차문맥 후속정보 상한 정찰."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c104
import GLIM3_114A_FIXED_QPPMI_GLEOM_RELATION_REPRODUCTION_LOCAL as a114
import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114


기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기본결과 = Path("glim3_372q_raw4_high_order_successor_ceiling_results.json")
최대행 = 256


def 파일해시(경로: Path) -> str:
    h = hashlib.sha256()
    with 경로.open("rb") as f:
        for 조각 in iter(lambda: f.read(8 << 20), b""):
            h.update(조각)
    return h.hexdigest()


def 앞바이트읽기(경로: Path, 수: int) -> tuple[str, int]:
    with 경로.open("rb") as f:
        원시 = f.read(수)
    본문 = 원시.decode("utf-8", errors="ignore")
    return 본문, len(원시)


def 문서나누기(본문: str) -> tuple[dict[str, list[tuple[str, str]]], dict[str, int]]:
    접음 = {"S": [], "T": [], "E": []}
    본해시: set[str] = set()
    중복 = 0
    빈문서 = 0
    for 줄 in 본문.splitlines():
        문서 = 줄.strip()
        if not 문서:
            빈문서 += 1
            continue
        바이트 = 문서.encode("utf-8")
        해시 = hashlib.sha256(바이트).hexdigest()
        if 해시 in 본해시:
            중복 += 1
            continue
        본해시.add(해시)
        번호 = int(해시[:8], 16) % 3
        접음[("S", "T", "E")[번호]].append((해시, 문서))
    교집합 = (
        set(x[0] for x in 접음["S"]) & set(x[0] for x in 접음["T"])
        | set(x[0] for x in 접음["S"]) & set(x[0] for x in 접음["E"])
        | set(x[0] for x in 접음["T"]) & set(x[0] for x in 접음["E"])
    )
    return 접음, {
        "unique_documents": len(본해시),
        "duplicate_documents_removed": 중복,
        "empty_lines": 빈문서,
        "split_hash_overlap": len(교집합),
    }


def 문서사건(문서: str):
    yield from a104.token_events(문서 + "\n")


def 원시문맥컴파일(S문서: list[tuple[str, str]], 어휘수: int):
    S본문 = "\n".join(문서 for _해시, 문서 in S문서)
    빈도, 낱말수, 경계수 = a104.word_frequencies(S본문)
    선택 = a104.select_vocabulary(빈도, max_vocab=어휘수)
    사전 = a104.ExactWordInterner.build(선택)

    후보출 = a104.SparseTopKGraph(a104.TOP_K)
    후보입 = a104.SparseTopKGraph(a104.TOP_K)
    for _해시, 문서 in S문서:
        앞 = None
        for 사건 in 문서사건(문서):
            if 사건 is None:
                앞 = None
                continue
            번호 = 사전.word_to_id.get(사건)
            if 번호 is None:
                앞 = None
                continue
            if 앞 is not None:
                후보출.update(앞, 번호)
                후보입.update(번호, 앞)
            앞 = 번호
    출후보 = c104.candidate_sets(후보출)
    입후보 = c104.candidate_sets(후보입)
    스냅 = c104.empty_snapshot(len(사전.words))
    for _해시, 문서 in S문서:
        앞 = None
        for 사건 in 문서사건(문서):
            if 사건 is None:
                앞 = None
                continue
            번호 = 사전.word_to_id.get(사건)
            if 번호 is None:
                앞 = None
                continue
            if 앞 is not None:
                c104.update_snapshot(스냅, 앞, 번호, 출후보, 입후보)
            앞 = 번호

    출력코드, 입력코드, 동점코드 = a114.code_triplet(사전, None)
    문맥 = a114.build_compiled_context(
        스냅, 출력코드, 입력코드, 동점코드, weight_mode="raw"
    )
    주소충돌 = len(사전.addresses) - len(set(사전.addresses))
    왕복오류 = sum(
        d114.decode_exact_word_address(주소) != 낱말
        for 낱말, 주소 in zip(사전.words, 사전.addresses)
    )
    return 사전, 문맥, 빈도, {
        "s_words": 낱말수,
        "s_boundaries": 경계수,
        "vocabulary": len(사전.words),
        "graph_transitions": int(스냅.transitions),
        "graph_edges": int(스냅.edges),
        "valid_signatures": int(np.count_nonzero(문맥.valid)),
        "address_collisions": 주소충돌,
        "address_roundtrip_errors": 왕복오류,
    }


def 맞춤소유권(사전, 문맥, 빈도) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    묶음: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    for 번호, 낱말 in enumerate(사전.words):
        if not bool(문맥.valid[번호]):
            continue
        횟수 = int(빈도.get(낱말, 0))
        if 횟수 <= 0:
            continue
        묶음[(int(math.floor(math.log2(횟수))), int(문맥.feature_counts[번호]))].append(번호)
    사상 = np.full(len(사전.words), -1, dtype=np.int32)
    가능 = np.zeros(len(사전.words), dtype=bool)
    for 열쇠 in sorted(묶음):
        원소 = sorted(묶음[열쇠], key=lambda x: hashlib.sha256(f"372Q:{x}".encode()).digest())
        if len(원소) < 2:
            continue
        이동 = 원소[1:] + 원소[:1]
        for 왼, 오른 in zip(원소, 이동):
            사상[왼] = 오른
            가능[왼] = True
    대상 = np.flatnonzero(가능)
    고정점 = int(np.count_nonzero(사상[대상] == 대상))
    빈도칸오류 = 0
    특징오류 = 0
    for 왼 in 대상:
        오른 = int(사상[왼])
        l빈 = int(math.floor(math.log2(int(빈도[사전.words[int(왼)]]))))
        r빈 = int(math.floor(math.log2(int(빈도[사전.words[오른]]))))
        빈도칸오류 += int(l빈 != r빈)
        특징오류 += int(문맥.feature_counts[int(왼)] != 문맥.feature_counts[오른])
    return 사상, 가능, {
        "derangeable_words": int(len(대상)),
        "fixed_points": 고정점,
        "frequency_bin_mismatches": 빈도칸오류,
        "feature_count_mismatches": 특징오류,
    }


def 삼항들(문서: str, 사전):
    창: list[int] = []
    위치 = 0
    for 사건 in 문서사건(문서):
        if 사건 is None:
            창.clear()
            continue
        번호 = 사전.word_to_id.get(사건)
        if 번호 is None:
            창.clear()
            continue
        창.append(번호)
        if len(창) >= 3:
            yield 위치, 창[-3], 창[-2], 창[-1]
        위치 += 1


def T학습(T문서, 사전, 문맥, 가능):
    사례: dict[int, dict[int, collections.Counter[int]]] = collections.defaultdict(
        lambda: collections.defaultdict(collections.Counter)
    )
    앞현재: set[int] = set()
    삼항: set[int] = set()
    V = len(사전.words)
    사용 = 0
    for _해시, 문서 in T문서:
        for _위치, a, x, y in 삼항들(문서, 사전):
            if not (문맥.valid[a] and 문맥.valid[x] and 문맥.valid[y] and 가능[a]):
                continue
            앞현재.add(a * V + x)
            삼항.add((a * V + x) * V + y)
            사례[x][y][a] += 1
            사용 += 1
    return 사례, 앞현재, 삼항, {"train_triples": 사용, "train_context_pairs": len(앞현재)}


def E고정(E문서, 사전, 문맥, 가능, 사례, 앞현재):
    V = len(사전.words)
    valid전체 = 0
    지원 = 0
    모호 = 0
    적격후보 = []
    쓴삼항: set[int] = set()
    for 문서해시, 문서 in E문서:
        for 위치, a, x, y in 삼항들(문서, 사전):
            if not (문맥.valid[a] and 문맥.valid[x] and 문맥.valid[y] and 가능[a]):
                continue
            valid전체 += 1
            출력들 = 사례.get(x)
            if not 출력들 or y not in 출력들:
                continue
            지원 += 1
            if len(출력들) < 2:
                continue
            모호 += 1
            if a * V + x in 앞현재:
                continue
            열쇠 = (a * V + x) * V + y
            if 열쇠 in 쓴삼항:
                continue
            쓴삼항.add(열쇠)
            고정 = hashlib.sha256(f"{문서해시}|{위치}|{a}|{x}|{y}".encode()).digest()
            적격후보.append((고정, 문서해시, 위치, a, x, y))
    적격후보.sort(key=lambda 행: 행[0])
    return 적격후보[:최대행], {
        "valid_e_triples": valid전체,
        "supported_target_triples": 지원,
        "ambiguous_supported_triples": 모호,
        "eligible_unseen_context_unique_triples": len(적격후보),
        "supported_coverage": 지원 / max(1, valid전체),
        "eligible_coverage": len(적격후보) / max(1, valid전체),
        "selected_rows": min(최대행, len(적격후보)),
    }


def 유일최고(점수: dict[int, int]) -> int | None:
    if not 점수:
        return None
    최고 = max(점수.values())
    승자 = [번호 for 번호, 값 in 점수.items() if 값 == 최고]
    return 승자[0] if len(승자) == 1 else None


def xnor(왼: int, 오른: int) -> int:
    return 256 - (왼 ^ 오른).bit_count()


def 채점(행들, 사전, 문맥, 사상, 사례):
    정답 = collections.Counter()
    선택차이 = collections.Counter()
    주소오류 = 0
    예시 = []
    for _고정, 문서해시, 위치, a, x, y in 행들:
        주력점수 = {}
        뒤점수 = {}
        사례점수 = {}
        a서명 = int(문맥.packed[a])
        a뒤서명 = int(문맥.packed[int(사상[a])])
        for 후보, 앞들 in 사례[x].items():
            주력점수[후보] = max(xnor(a서명, int(문맥.packed[앞])) for 앞 in 앞들)
            뒤점수[후보] = max(
                xnor(a뒤서명, int(문맥.packed[int(사상[앞])])) for 앞 in 앞들
            )
            사례점수[후보] = sum(앞들.values())
        주력 = 유일최고(주력점수)
        뒤 = 유일최고(뒤점수)
        빈도 = 유일최고(사례점수)
        사례전용 = 유일최고(사례점수)
        정답["main"] += int(주력 == y)
        정답["deranged"] += int(뒤 == y)
        정답["x_only"] += int(빈도 == y)
        정답["support_only"] += int(사례전용 == y)
        선택차이["main_vs_deranged"] += int(주력 != 뒤)
        선택차이["main_vs_x_only"] += int(주력 != 빈도)
        if 주력 is not None:
            주소오류 += int(d114.decode_exact_word_address(사전.addresses[주력]) != 사전.words[주력])
        if len(예시) < 12:
            예시.append({
                "doc_hash": 문서해시,
                "position": 위치,
                "context": [사전.words[a], 사전.words[x]],
                "target": 사전.words[y],
                "main": None if 주력 is None else 사전.words[주력],
                "x_only": None if 빈도 is None else 사전.words[빈도],
                "deranged": None if 뒤 is None else 사전.words[뒤],
            })
    n = len(행들)
    정확도 = {이름: 값 / max(1, n) for 이름, 값 in 정답.items()}
    차이율 = {이름: 값 / max(1, n) for 이름, 값 in 선택차이.items()}
    return 정확도, 차이율, 주소오류, 예시


def 실행(args) -> dict[str, object]:
    시작 = time.perf_counter()
    말뭉치 = Path(args.corpus).resolve()
    결과경로 = Path(args.results).resolve()
    본문, 읽은바이트 = 앞바이트읽기(말뭉치, args.bytes)
    접음, 분리감사 = 문서나누기(본문)
    사전, 문맥, 빈도, 컴파일감사 = 원시문맥컴파일(접음["S"], args.vocab)
    사상, 가능, 뒤감사 = 맞춤소유권(사전, 문맥, 빈도)
    사례, 앞현재, _삼항, 학습감사 = T학습(접음["T"], 사전, 문맥, 가능)
    행들, 덮개 = E고정(접음["E"], 사전, 문맥, 가능, 사례, 앞현재)

    입력통과 = (
        분리감사["split_hash_overlap"] == 0
        and 컴파일감사["address_collisions"] == 0
        and 컴파일감사["address_roundtrip_errors"] == 0
        and 뒤감사["fixed_points"] == 0
        and 뒤감사["frequency_bin_mismatches"] == 0
        and 뒤감사["feature_count_mismatches"] == 0
    )
    if args.smoke:
        판정 = "GLIM3_372Q_PIPELINE_SMOKE_PASS" if 입력통과 else "GLIM3_372Q_PIPELINE_SMOKE_FAIL"
        정확도, 차이율, 출력주소오류, 예시 = {}, {}, 0, []
        관문 = {"input_contract": 입력통과}
    elif not 입력통과 or 덮개["selected_rows"] < 64 or 덮개["supported_coverage"] < 0.20:
        판정 = "GLIM3_372Q_NO_SCORE"
        정확도, 차이율, 출력주소오류, 예시 = {}, {}, 0, []
        관문 = {
            "input_contract": 입력통과,
            "rows_ge_64": 덮개["selected_rows"] >= 64,
            "supported_coverage_ge_20pct": 덮개["supported_coverage"] >= 0.20,
        }
    else:
        정확도, 차이율, 출력주소오류, 예시 = 채점(행들, 사전, 문맥, 사상, 사례)
        관문 = {
            "input_contract": 입력통과,
            "rows_ge_64": len(행들) >= 64,
            "supported_coverage_ge_20pct": 덮개["supported_coverage"] >= 0.20,
            "main_vs_x_only_ge_5pp": 정확도["main"] - 정확도["x_only"] >= 0.05,
            "main_vs_deranged_ge_5pp": 정확도["main"] - 정확도["deranged"] >= 0.05,
            "main_vs_x_only_choice_diff_ge_20pct": 차이율["main_vs_x_only"] >= 0.20,
            "main_vs_deranged_choice_diff_ge_20pct": 차이율["main_vs_deranged"] >= 0.20,
            "support_only_exact_x_only": 정확도["support_only"] == 정확도["x_only"],
            "output_address_errors_zero": 출력주소오류 == 0,
        }
        판정 = "GLIM3_372Q_RAW4_HIGH_ORDER_INFORMATION_PASS" if all(관문.values()) else "GLIM3_372Q_RAW4_HIGH_ORDER_INFORMATION_FAIL"

    덮개보정 = {
        이름: 값 * 덮개["eligible_coverage"] for 이름, 값 in 정확도.items()
    }
    결과 = {
        "experiment": "GLIM3_372Q",
        "verdict": 판정,
        "claim_boundary": "raw4_context_similarity_information_ceiling_within_observed_bigram_support",
        "source": {
            "corpus": str(말뭉치),
            "corpus_prefix_bytes": 읽은바이트,
            "corpus_size": 말뭉치.stat().st_size,
            "full_corpus_sha256": None if args.smoke else 파일해시(말뭉치),
        },
        "documents": {이름: len(접음[이름]) for 이름 in ("S", "T", "E")},
        "split_audit": 분리감사,
        "compile_audit": 컴파일감사,
        "derangement_audit": 뒤감사,
        "train_audit": 학습감사,
        "coverage": 덮개,
        "conditional_accuracy": 정확도,
        "coverage_adjusted_accuracy": 덮개보정,
        "choice_difference": 차이율,
        "gates": 관문,
        "examples": 예시,
        "elapsed_seconds": time.perf_counter() - 시작,
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    결과경로.write_text(json.dumps(결과, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        "[VERDICT]",
        판정,
        f"rows={덮개['selected_rows']}",
        f"coverage={덮개['supported_coverage']:.6f}",
        f"main={정확도.get('main', float('nan')):.6f}",
        f"x_only={정확도.get('x_only', float('nan')):.6f}",
        f"deranged={정확도.get('deranged', float('nan')):.6f}",
        f"elapsed={결과['elapsed_seconds']:.3f}",
    )
    print(f"[RESULTS] {결과경로}")
    return 결과


def 파서():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default=str(기본말뭉치))
    p.add_argument("--bytes", type=int, default=20_000_000)
    p.add_argument("--vocab", type=int, default=5_000)
    p.add_argument("--results", default=str(기본결과))
    p.add_argument("--smoke", action="store_true")
    return p


if __name__ == "__main__":
    결과 = 실행(파서().parse_args())
    raise SystemExit(0 if 결과["verdict"].endswith("PASS") else 2)
