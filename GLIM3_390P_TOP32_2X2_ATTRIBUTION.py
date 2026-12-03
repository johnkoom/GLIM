#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 390P: 상위32 우위의 2x2 원인분해.

323A는 전체CCTC를 이겼지만 두 변수를 동시에 바꿨다.

    전체CCTC   = Σ_{모든 d}    dots[d] * C[d,t]     (전체 대여자 + dots 가중)
    상위32     = Σ_{d∈top32}            C[d,t]     (32명 절단  + 무가중)

323A 판정문: "이득이 절단에서 왔는지 무가중화에서 왔는지는 말할 수 없다."

390P는 같은 자산·같은 질의·같은 채점으로 빠진 두 칸을 채워 2x2를 닫는다.

              | dots 가중          | 무가중
    ----------|--------------------|--------------------
    전체 대여자 | A = 전체CCTC(기존)  | B = 전체무가중(신규)
    상위32     | C = 상위32가중(신규) | D = 상위32(기존)

    절단 효과   = (C-A) 와 (D-B)
    무가중 효과 = (B-A) 와 (D-C)

새 원리도 새 자료도 없다. 점수식 두 개를 추가로 계산할 뿐이다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

import GLIM3_323A_TOP32_INDEPENDENT_PROMOTION_COLAB as g323

CODE_VERSION = "GLIM3_390P_TOP32_2X2_ATTRIBUTION_V1"
ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "_glim3_390p_local" / "glim3_390p_results.json"


def 팔점수(graph, dots, candidates, donors, weighted: bool) -> list[int]:
    """323A 상위32점수와 같은 탐색 방식. 대여자 집합과 가중만 인자로 뺀다."""
    csr = graph["csr"]
    output = []
    for target in candidates:
        value = 0
        for donor in donors:
            start, end = csr.indptr[donor], csr.indptr[donor + 1]
            row = csr.indices[start:end]
            position = int(np.searchsorted(row, target))
            if position < len(row) and int(row[position]) == target:
                edge = int(csr.data[start + position])
                value += int(dots[donor]) * edge if weighted else edge
        output.append(value)
    return output


def 전체팔점수(graph, dots, candidates, weighted: bool) -> list[int]:
    """전체 대여자 팔은 열 단위로 계산한다. 가중일 때 323A 전체점수와 등가."""
    csc = graph["csc"]
    output = []
    for target in candidates:
        start, end = csc.indptr[target], csc.indptr[target + 1]
        donors = csc.indices[start:end]
        edges = csc.data[start:end]
        weights = dots[donors]
        if weighted:
            output.append(int(np.dot(weights, edges)))
        else:
            output.append(int(edges[weights > 0].sum()))
    return output


def 사분평가(graph, queries) -> dict[str, Any]:
    이름 = ("A_전체_가중", "B_전체_무가중", "C_상위32_가중", "D_상위32_무가중")
    hits = {n: [] for n in 이름}
    active = {n: [] for n in 이름}
    for query in queries:
        dots = g323.공유상태(graph, query["source"])
        상위대여자 = g323.상위32대여자(dots)
        rows = {
            "A_전체_가중": 전체팔점수(graph, dots, query["candidates"], True),
            "B_전체_무가중": 전체팔점수(graph, dots, query["candidates"], False),
            "C_상위32_가중": 팔점수(graph, dots, query["candidates"], 상위대여자, True),
            "D_상위32_무가중": 팔점수(graph, dots, query["candidates"], 상위대여자, False),
        }
        for name, scores in rows.items():
            choice = g323.고유양의선택(scores)
            hits[name].append(int(choice == query["answer"]))
            active[name].append(int(choice >= 0))
    n = max(1, len(queries))
    정확도 = {k: 100.0 * sum(v) / n for k, v in hits.items()}
    발동률 = {k: 100.0 * sum(v) / n for k, v in active.items()}
    구간별 = {}
    for segment in ("기존", "추가"):
        idx = [i for i, q in enumerate(queries) if q["segment"] == segment]
        구간별[segment] = {
            k: 100.0 * sum(hits[k][i] for i in idx) / max(1, len(idx)) for k in 이름
        }
    return {
        "accuracy_percent": 정확도,
        "activation_percent": 발동률,
        "by_segment": 구간별,
        "hits": hits,
        "queries": len(queries),
    }


def 실행(args: argparse.Namespace) -> dict[str, Any]:
    시작 = time.perf_counter()
    말뭉치 = Path(args.corpus) if args.corpus else g323.로컬말뭉치
    자산 = Path(args.assets) if args.assets else g323.로컬322
    최대바이트 = min(args.bytes or 20_000_000, 말뭉치.stat().st_size)
    기준바이트 = args.base_bytes or 10_000_000

    words, addresses, graph, assets = g323.저장자산읽기(자산)
    word_id = {word: index for index, word in enumerate(words)}
    frequency, test_rows, full_seen, scan = g323.자료한번훑기(
        말뭉치, 최대바이트, 기준바이트, word_id
    )
    pools = g323.문항후보풀(test_rows, words, word_id, frequency, graph, full_seen)
    discovery = g323.발견문항(pools, words, word_id, args.discovery)
    excluded = {q["group"] for q in discovery}
    independent, _ = g323.독립문항(
        pools, words, word_id, excluded, args.independent
    )

    발견 = 사분평가(graph, discovery)
    독립 = 사분평가(graph, independent)

    groups = [q["group"] for q in independent]
    부트 = {
        "C_minus_A": g323.문장묶음붓스트랩(
            독립["hits"]["C_상위32_가중"], 독립["hits"]["A_전체_가중"],
            groups, 390_201, args.reps,
        ),
        "D_minus_C": g323.문장묶음붓스트랩(
            독립["hits"]["D_상위32_무가중"], 독립["hits"]["C_상위32_가중"],
            groups, 390_202, args.reps,
        ),
        "B_minus_A": g323.문장묶음붓스트랩(
            독립["hits"]["B_전체_무가중"], 독립["hits"]["A_전체_가중"],
            groups, 390_203, args.reps,
        ),
        "D_minus_B": g323.문장묶음붓스트랩(
            독립["hits"]["D_상위32_무가중"], 독립["hits"]["B_전체_무가중"],
            groups, 390_204, args.reps,
        ),
    }

    독립정확도 = 독립["accuracy_percent"]
    절단효과 = {
        "with_weight_C_minus_A": 독립정확도["C_상위32_가중"] - 독립정확도["A_전체_가중"],
        "without_weight_D_minus_B": 독립정확도["D_상위32_무가중"] - 독립정확도["B_전체_무가중"],
    }
    무가중효과 = {
        "all_donors_B_minus_A": 독립정확도["B_전체_무가중"] - 독립정확도["A_전체_가중"],
        "top32_D_minus_C": 독립정확도["D_상위32_무가중"] - 독립정확도["C_상위32_가중"],
    }
    총효과 = 독립정확도["D_상위32_무가중"] - 독립정확도["A_전체_가중"]

    결과 = {
        "code_version": CODE_VERSION,
        "stage": "attribution_2x2",
        "performance_opened": True,
        "note": "새 원리 없음. 323A 자산·질의·채점 그대로, 점수식 두 칸만 추가.",
        "discovery": {k: 발견[k] for k in ("accuracy_percent", "activation_percent", "queries")},
        "independent": {k: 독립[k] for k in ("accuracy_percent", "activation_percent", "by_segment", "queries")},
        "truncation_effect_pp": 절단효과,
        "unweighting_effect_pp": 무가중효과,
        "total_effect_pp_D_minus_A": 총효과,
        "bootstrap_95": 부트,
        "configuration": {
            "backprop": 0,
            "float_learning": 0,
            "graph_retrained": 0,
            "new_data": 0,
            "top_k": 32,
            "discovery_per_segment": args.discovery,
            "independent_per_segment": args.independent,
            "bootstrap_reps": args.reps,
            "corpus_bytes": 최대바이트,
        },
        "scan_audit": scan,
        "assets": {"csr_sha256": assets.get("csr_sha256"), "csr_edges": assets.get("csr_edges")},
        "elapsed_seconds": time.perf_counter() - 시작,
    }
    출력 = Path(args.output)
    출력.parent.mkdir(parents=True, exist_ok=True)
    출력.write_text(
        json.dumps(결과, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return 결과


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=None)
    parser.add_argument("--assets", default=None)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--discovery", type=int, default=48)
    parser.add_argument("--independent", type=int, default=96)
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--bytes", type=int, default=None)
    parser.add_argument("--base-bytes", type=int, default=None)
    args = parser.parse_args()
    결과 = 실행(args)
    print(json.dumps(결과["independent"]["accuracy_percent"], ensure_ascii=False, indent=2))
    print("절단효과", json.dumps(결과["truncation_effect_pp"], ensure_ascii=False))
    print("무가중효과", json.dumps(결과["unweighting_effect_pp"], ensure_ascii=False))
    print("총효과", 결과["total_effect_pp_D_minus_A"])


if __name__ == "__main__":
    main()
