# -*- coding: utf-8 -*-
"""GLIM3 392P: 곡선 모양이 신호인가 잡음인가 (성능 미개봉 대조판).

391P는 모양이 낱말마다 다르고 그 차이를 빈도가 설명하지 못함을 관측했으나,
뒤섞기 대조가 없어 **신호인지 잡음인지 갈리지 않았다**. 무작위 변동도
"빈도로 설명 안 됨"은 똑같이 통과한다. 392P가 그 칸을 채운다.

뒤섞기 정의(사전등록, 한 가지만 쓴다):

    행내 가중치 섞기 — 각 낱말의 대여 상대 집합과 대여량 multiset을 그대로 두고,
    어느 상대에게 얼마를 주는지만 무작위로 재배치한다. 1-hop 통계(행합·차수·
    값분포)는 완전 보존되고, **값이 특정 상대에 붙어 있다는 사실만** 파괴된다.
    dots는 2-hop이므로 여기서만 차이가 난다.

세 관문:

  G1 구조존재  실제 모양분산이 뒤섞기 씨앗 전부의 밖에 있는가.
               안에 있으면 391P의 모양차이는 잡음이고 2번 소득이 소멸한다.
  G2 정체결부  같은 어간 쌍(동생은/동생이)의 모양거리가 빈도매칭 무작위 쌍보다
               가까운가. 붓스트랩 95% 구간이 0을 포함하면 실패.
  G3 대조붕괴  뒤섞기 그래프에서 G2 이점이 사라지는가. 뒤섞기에서도 어간쌍이
               가까우면 그 근접은 그래프 구조가 아니라 표본 편향에서 온 것이다.

G3가 결정적이다. 진짜에서 닮고 가짜에서 안 닮아야 모양이 낱말 정체를 담는다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import GLIM3_323A_TOP32_INDEPENDENT_PROMOTION_COLAB as g323  # noqa: E402
from GLIM3_391P_SELF_TRUNCATION_SHAPE import K_OBS, 모양벡터  # noqa: E402

CODE_VERSION = "GLIM3_392P_SHAPE_IS_SIGNAL_V1"
DEFAULT_ASSETS = ROOT / "_glim3_322a_full"
DEFAULT_OUTPUT = ROOT / "_glim3_392p_local" / "glim3_392p_results.json"

조사목록 = ("에서는", "에게서", "으로는", "에서", "에게", "으로", "까지", "부터",
          "조차", "마저", "보다", "처럼", "같이", "이나", "라도",
          "은", "는", "이", "가", "을", "를", "의", "에", "와", "과", "도", "만", "로")
최소어간길이 = 2
십분위수 = 10


def 어간(word: str) -> str | None:
    """어절 끝에서 가장 긴 조사를 떼어 어간을 얻는다. 사전·형태소분석기 미사용."""
    for 조사 in sorted(조사목록, key=len, reverse=True):
        if word.endswith(조사) and len(word) - len(조사) >= 최소어간길이:
            return word[: -len(조사)]
    return None


def 어간쌍모으기(words: list[str], 최대쌍: int, rng) -> list[tuple[int, int]]:
    묶음: dict[str, list[int]] = {}
    for index, word in enumerate(words):
        stem = 어간(word)
        if stem is not None:
            묶음.setdefault(stem, []).append(index)
    쌍 = []
    for members in 묶음.values():
        if len(members) < 2:
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                쌍.append((members[i], members[j]))
    if len(쌍) > 최대쌍:
        고른 = rng.choice(len(쌍), size=최대쌍, replace=False)
        쌍 = [쌍[int(k)] for k in 고른]
    return 쌍


def 행내섞기(csr: sparse.csr_matrix, seed: int) -> dict[str, Any]:
    """각 행의 data만 행 안에서 치환. 행합·차수·값분포 보존, 값-상대 결합만 파괴."""
    rng = np.random.default_rng(seed)
    data = csr.data.copy()
    indptr = csr.indptr
    for r in range(csr.shape[0]):
        start, end = indptr[r], indptr[r + 1]
        if end - start > 1:
            rng.shuffle(data[start:end])
    새csr = sparse.csr_matrix((data, csr.indices.copy(), indptr.copy()), shape=csr.shape)
    새csr.sort_indices()
    새csc = 새csr.tocsc(); 새csc.sort_indices()
    return {
        "csr": 새csr, "csc": 새csc,
        "eligible": (np.diff(새csc.indptr) > 0) & (np.diff(새csc.indptr) <= g323.다리열상한),
    }


def 모양표(graph, 대상: np.ndarray, tag: str, progress: bool, t0: float) -> tuple[np.ndarray, np.ndarray]:
    모양 = np.zeros((len(대상), K_OBS), dtype=np.float64)
    유효 = np.zeros(len(대상), dtype=bool)
    for i, w in enumerate(대상):
        s, m, _ = 모양벡터(g323.공유상태(graph, int(w)))
        모양[i] = s
        유효[i] = m > 0
        if progress and i % 10000 == 0:
            g323.진행(tag, done=i, total=len(대상), elapsed=round(time.perf_counter() - t0, 1))
    return 모양, 유효


def 쌍거리(모양: np.ndarray, 쌍: list[tuple[int, int]], 색인: dict[int, int]) -> np.ndarray:
    출력 = []
    for a, b in 쌍:
        ia, ib = 색인.get(a), 색인.get(b)
        if ia is None or ib is None:
            continue
        출력.append(float(np.linalg.norm(모양[ia] - 모양[ib])))
    return np.asarray(출력, dtype=np.float64)


def 빈도매칭짝(쌍, 대여량, 칸, 칸별목록, rng) -> list[tuple[int, int]]:
    """각 어간쌍의 두 낱말을 같은 대여량 십분위의 무작위 낱말로 각각 대체."""
    출력 = []
    for a, b in 쌍:
        후보a = 칸별목록[칸[a]]
        후보b = 칸별목록[칸[b]]
        if len(후보a) < 2 or len(후보b) < 2:
            continue
        출력.append((int(rng.choice(후보a)), int(rng.choice(후보b))))
    return 출력


def 붓스트랩차이(x: np.ndarray, y: np.ndarray, seed: int, reps: int) -> dict[str, float]:
    """중앙값 차이(x-y)의 붓스트랩 95% 구간. 음수여야 x가 더 가깝다."""
    rng = np.random.default_rng(seed)
    표본 = np.empty(reps, dtype=np.float64)
    for r in range(reps):
        xi = rng.integers(0, len(x), len(x))
        yi = rng.integers(0, len(y), len(y))
        표본[r] = np.median(x[xi]) - np.median(y[yi])
    return {
        "median_difference": float(np.median(x) - np.median(y)),
        "ci_low": float(np.percentile(표본, 2.5)),
        "ci_high": float(np.percentile(표본, 97.5)),
    }


def 실행(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    words, _addr, graph, assets = g323.저장자산읽기(Path(args.assets))
    어휘 = len(words)
    rng = np.random.default_rng(392_001)

    대상 = np.arange(어휘)
    색인 = {int(w): i for i, w in enumerate(대상)}
    대여량 = np.asarray(graph["csr"].sum(axis=1)).ravel()
    순위 = np.argsort(np.argsort(대여량))
    칸 = np.minimum((순위 * 십분위수) // max(1, 어휘), 십분위수 - 1)
    칸별목록 = [np.flatnonzero(칸 == b) for b in range(십분위수)]

    쌍 = 어간쌍모으기(words, args.max_pairs, rng)
    짝 = 빈도매칭짝(쌍, 대여량, 칸, 칸별목록, rng)

    실제모양, 실제유효 = 모양표(graph, 대상, "real", args.progress, t0)
    실제분산 = float(np.mean(실제모양[실제유효].var(axis=0)))
    실제어간 = 쌍거리(실제모양, 쌍, 색인)
    실제무작위 = 쌍거리(실제모양, 짝, 색인)
    실제G2 = 붓스트랩차이(실제어간, 실제무작위, 392_101, args.reps)

    뒤섞기분산: list[float] = []
    뒤섞기G2: list[dict[str, float]] = []
    for s in range(args.shuffles):
        seed = 392_500 + s
        가짜 = 행내섞기(graph["csr"], seed)
        가짜모양, 가짜유효 = 모양표(가짜, 대상, f"shuffle{s}", args.progress, t0)
        뒤섞기분산.append(float(np.mean(가짜모양[가짜유효].var(axis=0))))
        뒤섞기G2.append(붓스트랩차이(
            쌍거리(가짜모양, 쌍, 색인), 쌍거리(가짜모양, 짝, 색인), 392_200 + s, args.reps
        ))
        del 가짜, 가짜모양

    g1 = bool(실제분산 > max(뒤섞기분산) or 실제분산 < min(뒤섞기분산))
    g2 = bool(실제G2["ci_high"] < 0.0)
    g3 = bool(all(sh["ci_high"] >= 0.0 for sh in 뒤섞기G2))

    결과 = {
        "code_version": CODE_VERSION,
        "stage": "control_only",
        "performance_opened": False,
        "note": "정확도·AUC 미측정. 후보풀 미사용. 뒤섞기 정의는 행내 가중치 치환 하나뿐.",
        "vocabulary": 어휘,
        "stem_pairs": len(쌍),
        "frequency_matched_pairs": len(짝),
        "gates": {
            "G1_structure_exists": g1,
            "G2_identity_binds_shape": g2,
            "G3_control_collapses": g3,
        },
        "G1": {"real_variance": 실제분산, "shuffled_variance": 뒤섞기분산,
               "shuffles": args.shuffles},
        "G2": {"real": 실제G2,
               "stem_distance_median": float(np.median(실제어간)),
               "matched_distance_median": float(np.median(실제무작위))},
        "G3": {"shuffled": 뒤섞기G2},
        "configuration": {
            "observation_window": K_OBS, "deciles": 십분위수,
            "bootstrap_reps": args.reps, "max_pairs": args.max_pairs,
            "particles_used": list(조사목록), "min_stem_length": 최소어간길이,
            "backprop": 0, "float_learning": 0, "new_data": 0,
            "candidate_pool_used": 0, "morphological_analyzer_used": 0,
        },
        "assets": {"csr_sha256": assets.get("csr_sha256"), "csr_edges": assets.get("csr_edges")},
        "elapsed_seconds": time.perf_counter() - t0,
    }
    출력 = Path(args.output)
    출력.parent.mkdir(parents=True, exist_ok=True)
    출력.write_text(json.dumps(결과, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8")
    return 결과


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", default=str(DEFAULT_ASSETS))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--shuffles", type=int, default=3)
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--max-pairs", type=int, default=20000)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    결과 = 실행(args)
    print(json.dumps({k: 결과[k] for k in ("gates", "G1", "G2", "G3", "stem_pairs")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
