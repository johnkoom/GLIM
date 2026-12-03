# -*- coding: utf-8 -*-
"""GLIM3 391P: 대여자 세기 곡선의 모양이 낱말마다 다른가 (성능 미개봉 관측판).

390A는 상위32 절단이 이득의 원인임을 확정했으나, 32는 사람이 고른 상수다.
"낱말마다 절단점이 스스로 갈린다"를 주장하려면 그 앞칸이 먼저 서야 한다 —
**곡선 모양이 낱말마다 실제로 다른가.**

탐침(scratchpad/probe_assets.py)에서 최대 절대낙차 위치가 12표본 전부 1~6에
붕괴했다. 멱법칙 꼬리 때문에 낙차 최대점은 항상 앞머리다. 낙차 정의를 바꿔가며
32 근처에 낭떠러지를 만들어내는 건 390A가 금지한 숫자수리이므로, 정의를 고르는
대신 **정규화한 곡선 모양 자체**를 관측한다.

  각 낱말 w:  dots(w) 내림차순 정렬 → 상위 관측창 K_OBS를 v[0]으로 나눔 → 모양 s_w

세 관문 (사전등록, 성능·정확도 일절 열지 않음):

  G1 모양차이   낱말별 모양이 서로 다른가. 모양벡터 표준편차 중앙값이
                재현오차(같은 낱말 재계산)보다 크게 커야 한다. 실패하면
                곡선이 하나뿐이고 자기절단은 태어나기 전에 죽는다.
  G2 빈도독립   그 차이가 빈도(대여량)로 설명되지 않는가. 대여량 십분위 안에서
                남는 분산 비율이 절반 이상이어야 한다. 실패하면 빈도 재발견이다.
  G3 32유의미   상위32 비중이 낱말마다 흩어지는가. 한 점에 몰리면 32는
                구조가 아니라 임의 상수였다는 뜻이다.

판정에 쓰지 않는 보조 관측만 추가로 기록한다(사후 낚시 방지).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import GLIM3_323A_TOP32_INDEPENDENT_PROMOTION_COLAB as g323  # noqa: E402

CODE_VERSION = "GLIM3_391P_SELF_TRUNCATION_SHAPE_V1"
DEFAULT_ASSETS = ROOT / "_glim3_322a_full"
DEFAULT_OUTPUT = ROOT / "_glim3_391p_local" / "glim3_391p_results.json"

K_OBS = 256          # 모양 관측창. 32를 포함하되 그 8배까지 본다.
십분위수 = 10
G2_최소잔여분산 = 0.50
G3_최소사분위폭 = 0.02


def 모양벡터(dots: np.ndarray) -> tuple[np.ndarray, int, float]:
    """정렬 후 v[0]으로 정규화한 상위 K_OBS 곡선. 짧으면 0으로 채운다."""
    active = dots[dots > 0]
    m = int(active.size)
    if m == 0:
        return np.zeros(K_OBS, dtype=np.float64), 0, 0.0
    v = np.sort(active)[::-1].astype(np.float64)
    top = v[:K_OBS]
    shape = np.zeros(K_OBS, dtype=np.float64)
    shape[: top.size] = top / top[0]
    상위32비중 = float(v[:32].sum() / v.sum())
    return shape, m, 상위32비중


def 실행(args: argparse.Namespace) -> dict[str, Any]:
    시작 = time.perf_counter()
    words, _addresses, graph, assets = g323.저장자산읽기(Path(args.assets))
    어휘 = len(words)
    대상 = np.arange(어휘) if args.words <= 0 else np.random.default_rng(391_001).choice(
        어휘, size=min(args.words, 어휘), replace=False
    )

    모양 = np.zeros((len(대상), K_OBS), dtype=np.float64)
    대여자수 = np.zeros(len(대상), dtype=np.int64)
    상위32비중 = np.zeros(len(대상), dtype=np.float64)
    대여량 = np.asarray(graph["csr"].sum(axis=1)).ravel()[대상]

    for i, w in enumerate(대상):
        s, m, r32 = 모양벡터(g323.공유상태(graph, int(w)))
        모양[i], 대여자수[i], 상위32비중[i] = s, m, r32
        if args.progress and i % 5000 == 0:
            g323.진행("shape", done=i, total=len(대상),
                     elapsed=round(time.perf_counter() - 시작, 1))

    유효 = 대여자수 > 0
    모양유효 = 모양[유효]

    # G1 — 낱말별 모양차이 대 재현오차.
    자리별표준편차 = 모양유효.std(axis=0)
    모양차이 = float(np.median(자리별표준편차))
    표본 = 대상[유효][: min(8, int(유효.sum()))]
    재현 = [모양벡터(g323.공유상태(graph, int(w)))[0] for w in 표본]
    재현2 = [모양벡터(g323.공유상태(graph, int(w)))[0] for w in 표본]
    재현오차 = float(np.max([np.abs(a - b).max() for a, b in zip(재현, 재현2)])) if 표본.size else 0.0
    g1 = 모양차이 > max(재현오차 * 10, 1e-6)

    # G2 — 대여량 십분위 안에서 남는 모양 분산 비율.
    순위 = np.argsort(np.argsort(대여량[유효]))
    칸 = np.minimum((순위 * 십분위수) // max(1, 순위.size), 십분위수 - 1)
    전체분산 = float(np.mean(모양유효.var(axis=0)))
    칸내분산 = float(np.mean([
        모양유효[칸 == b].var(axis=0).mean() for b in range(십분위수) if np.any(칸 == b)
    ]))
    잔여분산비율 = (칸내분산 / 전체분산) if 전체분산 > 0 else 0.0
    g2 = 잔여분산비율 >= G2_최소잔여분산

    # G3 — 상위32 비중이 흩어지는가.
    비중유효 = 상위32비중[유효]
    사분위폭 = float(np.percentile(비중유효, 75) - np.percentile(비중유효, 25))
    g3 = 사분위폭 >= G3_최소사분위폭

    결과 = {
        "code_version": CODE_VERSION,
        "stage": "observation_only",
        "performance_opened": False,
        "note": "정확도·AUC·자유생성 일절 측정하지 않음. 시험지(후보풀) 미사용.",
        "vocabulary": 어휘,
        "words_scanned": int(len(대상)),
        "words_with_donors": int(유효.sum()),
        "gates": {
            "G1_shape_varies": bool(g1),
            "G2_frequency_independent": bool(g2),
            "G3_top32_meaningful": bool(g3),
        },
        "G1": {"median_positionwise_std": 모양차이, "recompute_error": 재현오차},
        "G2": {"within_decile_variance_ratio": 잔여분산비율,
               "threshold": G2_최소잔여분산,
               "total_variance": 전체분산, "within_variance": 칸내분산},
        "G3": {"top32_mass_iqr": 사분위폭, "threshold": G3_최소사분위폭,
               "top32_mass_median": float(np.median(비중유효)),
               "top32_mass_p05": float(np.percentile(비중유효, 5)),
               "top32_mass_p95": float(np.percentile(비중유효, 95))},
        "auxiliary_not_for_verdict": {
            "donor_count_median": float(np.median(대여자수[유효])),
            "donor_count_p05": float(np.percentile(대여자수[유효], 5)),
            "donor_count_p95": float(np.percentile(대여자수[유효], 95)),
            "mean_shape_head": 모양유효.mean(axis=0)[:64].tolist(),
            "shape_std_head": 자리별표준편차[:64].tolist(),
        },
        "configuration": {
            "observation_window": K_OBS, "deciles": 십분위수,
            "backprop": 0, "float_learning": 0, "new_data": 0,
            "candidate_pool_used": 0, "top_k_search": 0,
        },
        "assets": {"csr_sha256": assets.get("csr_sha256"),
                   "csr_edges": assets.get("csr_edges")},
        "elapsed_seconds": time.perf_counter() - 시작,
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
    parser.add_argument("--words", type=int, default=0, help="0이면 전수")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    결과 = 실행(args)
    print(json.dumps({"gates": 결과["gates"], "G1": 결과["G1"],
                      "G2": 결과["G2"], "G3": 결과["G3"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
