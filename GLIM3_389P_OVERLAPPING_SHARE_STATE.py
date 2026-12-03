#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 389P: 겹친 몫 예측상태 vs 343P 단단한 한-상태 귀속.

343P는 이력을 최빈 다음 글몸 하나에 못박았고, B반례에서 778개 중 501개가
개별 이력보다 손실이 커서 갈라졌다(발동률 27.36% -> 6.89% 수축).

389P는 같은 이력 집합·같은 자료·같은 손실함수를 쓰고 귀속 방식만 바꾼다.
이력을 하나에 못박지 않고 관측된 미래들의 몫으로 겹쳐 들고 간다.

  343P: 상태(앞) = 최빈 뒤
  389P: 몫(앞, s) = B학습에서 앞 다음에 s가 온 횟수  (argmax 없음)
        상태행(s) = Σ_앞 몫(앞,s) * 앞의 관측 분포

1차 지표는 발동률이 아니라 **B반례 손실에서 개별 이력에게 지는 비율**이다.
겹친 몫은 이력을 가르지 않으므로 발동률은 정의상 높아진다.

상태는 실제 관측된 58비트 미래 값 자체이며 학습된 잠재 부류가 아니다.
몫은 이력마다 길이가 다른 희소 정수이며 고정폭으로 접지 않는다.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import time
from typing import Any

import GLIM3_343P_미래등가_예측상태_직접판 as g343

CODE_VERSION = "GLIM3_389P_OVERLAPPING_SHARE_STATE_V1"
ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "_glim3_389p_local" / "glim3_389p_results.json"


def 겹친상태행(
    개별행: dict[int, collections.Counter],
    개별합: collections.Counter,
    이력들: set[int],
) -> tuple[dict[int, collections.Counter], collections.Counter]:
    """몫(앞,s) = 개별행[앞][s]. 상태행(s) = Σ 몫 * 앞의 분포."""
    상태행: dict[int, collections.Counter] = {}
    상태합: collections.Counter = collections.Counter()
    for 앞 in 이력들:
        행 = 개별행.get(앞)
        if not 행:
            continue
        총 = 개별합.get(앞, 0)
        if 총 <= 0:
            continue
        for 상태, 몫 in 행.items():
            목표 = 상태행.setdefault(상태, collections.Counter())
            for 뒤, 횟수 in 행.items():
                목표[뒤] += 몫 * 횟수
            상태합[상태] += 몫 * 총
    return 상태행, 상태합


def 겹친예측(
    앞: int,
    개별행: dict[int, collections.Counter],
    상태행: dict[int, collections.Counter],
    상태합: collections.Counter,
) -> tuple[collections.Counter, int]:
    """이력의 예측 = 자기 몫으로 가중한 상태행들의 합. argmax·절단 없음."""
    행 = 개별행.get(앞)
    if not 행:
        return collections.Counter(), 0
    합쳐진: collections.Counter = collections.Counter()
    총계 = 0
    for 상태, 몫 in 행.items():
        원본 = 상태행.get(상태)
        if not 원본:
            continue
        for 뒤, 횟수 in 원본.items():
            합쳐진[뒤] += 몫 * 횟수
        총계 += 몫 * 상태합.get(상태, 0)
    return 합쳐진, 총계


def 반례손실비교(자료: dict[str, Any], 제안: dict[int, int]) -> dict[str, Any]:
    """343P와 같은 자리에서 같은 손실함수로 겹친 몫을 평가한다."""
    B학습쌍 = 자료["pairs"][2]
    B반례쌍 = 자료["pairs"][3]
    무문맥 = 자료["nexts"][2]
    무문맥합 = sum(무문맥.values())

    개별행, 개별합 = g343.행표(B학습쌍)
    단단행, 단단합 = g343.행표(B학습쌍, 제안)
    반례행, 반례합 = g343.행표(B반례쌍)

    이력들 = set(제안.keys())
    상태행, 상태합 = 겹친상태행(개별행, 개별합, 이력들)

    단단패 = 0
    겹침패 = 0
    비교이력 = 0
    단단총손실 = 0
    겹침총손실 = 0
    개별총손실 = 0
    for 앞 in sorted(이력들):
        사건 = 반례행.get(앞)
        if 사건 is None or 반례합.get(앞, 0) < 4:
            continue
        비교이력 += 1
        개별손실 = 0
        단단손실 = 0
        겹침손실 = 0
        겹친행, 겹친합 = 겹친예측(앞, 개별행, 상태행, 상태합)
        상태 = 제안[앞]
        for 뒤, 횟수 in 사건.items():
            n, d = g343.확률분수(개별행.get(앞), 개별합.get(앞, 0), 뒤, 무문맥, 무문맥합)
            개별손실 += 횟수 * g343.부호손실Q16(n, d)
            n, d = g343.확률분수(단단행.get(상태), 단단합.get(상태, 0), 뒤, 무문맥, 무문맥합)
            단단손실 += 횟수 * g343.부호손실Q16(n, d)
            n, d = g343.확률분수(
                겹친행 if 겹친합 > 0 else None, 겹친합, 뒤, 무문맥, 무문맥합
            )
            겹침손실 += 횟수 * g343.부호손실Q16(n, d)
        개별총손실 += 개별손실
        단단총손실 += 단단손실
        겹침총손실 += 겹침손실
        if 개별손실 + 58 * g343.Q < 단단손실:
            단단패 += 1
        if 개별손실 + 58 * g343.Q < 겹침손실:
            겹침패 += 1

    몫크기 = [len(개별행[앞]) for 앞 in 이력들 if 개별행.get(앞)]
    return {
        "compared_histories": 비교이력,
        "hard_state_losses_to_individual": 단단패,
        "overlapping_share_losses_to_individual": 겹침패,
        "hard_state_loss_rate": 단단패 / 비교이력 if 비교이력 else 0.0,
        "overlapping_share_loss_rate": 겹침패 / 비교이력 if 비교이력 else 0.0,
        "total_loss_individual_q16": 개별총손실,
        "total_loss_hard_state_q16": 단단총손실,
        "total_loss_overlapping_q16": 겹침총손실,
        "proposed_histories": len(이력들),
        "share_size_mean": sum(몫크기) / len(몫크기) if 몫크기 else 0.0,
        "share_size_max": max(몫크기) if 몫크기 else 0,
        "distinct_states_touched": len(상태행),
    }


def 실행(args: argparse.Namespace) -> dict[str, Any]:
    시작 = time.perf_counter()
    자료 = g343.자료읽기(Path(args.corpus), args.bytes, args.seconds)
    제안 = g343.상태제안(자료, args.support)
    동결, 분리감사 = g343.반례분리(자료, 제안)
    비교 = 반례손실비교(자료, 제안)

    결과 = {
        "code_version": CODE_VERSION,
        "stage": "counterexample_loss_comparison",
        "performance_opened": False,
        "corpus_bytes": args.bytes,
        "baseline_343P": {
            "split_histories": 분리감사["split_histories"],
            "compared_histories": 분리감사["compared_histories"],
            "surviving_histories": 분리감사["surviving_histories"],
            "surviving_states": 분리감사["surviving_states"],
        },
        "comparison": 비교,
        "verdict": (
            "GLIM3_389P_OVERLAP_BEATS_HARD_STATE"
            if 비교["overlapping_share_loss_rate"] < 비교["hard_state_loss_rate"]
            else "GLIM3_389P_OVERLAP_DOES_NOT_BEAT_HARD_STATE"
        ),
        "configuration": {
            "argmax_calls": 0,
            "top_k": 0,
            "latent_classes": 0,
            "fixed_width_projection": 0,
            "backprop": 0,
            "state_definition": "observed 58-bit future value",
            "share_definition": "B-train count of (history -> future)",
            "loss_function": "343P 확률분수 + 부호손실Q16 (unchanged)",
        },
        "elapsed_seconds": time.perf_counter() -시작,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    g343.원자JSON쓰기(Path(args.output), 결과)
    return 결과


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(g343.기본말뭉치))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--bytes", type=int, default=20_000_000)
    parser.add_argument("--seconds", type=float, default=600.0)
    parser.add_argument("--support", type=int, default=4)
    args = parser.parse_args()
    결과 = 실행(args)
    print(json.dumps(결과["baseline_343P"], ensure_ascii=False, indent=2))
    print(json.dumps(결과["comparison"], ensure_ascii=False, indent=2))
    print(결과["verdict"])


if __name__ == "__main__":
    main()
