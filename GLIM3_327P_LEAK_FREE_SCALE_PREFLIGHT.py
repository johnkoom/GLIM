#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 327P: 누출 없는 동일 자연문항에서 10MB와 20MB CCTC를 맞댄다."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import time


코드버전 = "GLIM3_327P_LEAK_FREE_SCALE_PREFLIGHT_V1"
출력경로 = Path("_glim3_327p_local/glim3_327p_leak_free_scale_preflight_results.json")
작은바이트 = 10_000_000
큰바이트 = 20_000_000
붓스트랩횟수 = 2_000


def 진행(표지: str, **값) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 모듈읽기(파일명: str, 이름: str):
    경로 = Path(__file__).with_name(파일명)
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    모듈 = importlib.util.module_from_spec(명세)
    assert 명세.loader is not None
    명세.loader.exec_module(모듈)
    return 모듈


def 짝붓스트랩(앞, 뒤, 씨앗: int):
    import random
    난수 = random.Random(씨앗)
    n = len(앞)
    차이 = []
    for _ in range(붓스트랩횟수):
        합 = 0
        for _j in range(n):
            i = 난수.randrange(n)
            합 += 앞[i] - 뒤[i]
        차이.append(100.0 * 합 / n)
    차이.sort()
    return [차이[int(0.025 * len(차이))], 차이[int(0.975 * len(차이))]]


def 실행():
    시작 = time.perf_counter()
    m322 = 모듈읽기("GLIM3_322A_FULL_SCALE_CCTC_COLAB.py", "glim3_322_for_327p")
    m323 = 모듈읽기("GLIM3_323A_TOP32_INDEPENDENT_PROMOTION_COLAB.py", "glim3_323_for_327p")
    m325 = 모듈읽기("GLIM3_325P_LEAK_FREE_NATURAL_UNSEEN_PLATE.py", "glim3_325_for_327p")

    낱말들, 주소들, 큰장, 자산 = m323.저장자산읽기(m323.로컬322)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    빈도, 시험행, 직접쌍, 훑기 = m323.자료한번훑기(
        m323.로컬말뭉치, 큰바이트, 작은바이트, 낱말번호
    )

    # 실제 공식 함수와 같은 자료형으로 앞 10MB 연결장을 다시 만든다.
    연결수 = m322.둘째통과(m323.로컬말뭉치, 큰바이트, 작은바이트, 낱말번호)
    작은장 = m322.희소그래프(
        연결수["base_pairs"], 연결수["base_row"], 연결수["base_in"],
        연결수["base_total"], len(낱말들), "GRAPH-10M"
    )

    구간후보, 순위 = m325.기본문항후보(
        m323, 시험행, 낱말들, 낱말번호, 빈도, 큰장, 직접쌍
    )
    기본문항 = m325.기본문항고정(구간후보)
    if len(기본문항) != 300:
        raise RuntimeError(f"기본문항 부족: {len(기본문항)}")

    뒤섞기들 = []
    뒤섞기감사 = []
    for 씨앗 in m325.대여자뒤섞기씨앗들:
        배선, 고정, 칸수, 활성 = m323.빈도차수뒤섞기(낱말들, 빈도, 큰장, 씨앗)
        뒤섞기들.append(배선)
        뒤섞기감사.append({"seed": 씨앗, "fixed": 고정, "bins": 칸수, "active": 활성})

    씨앗결과 = []
    합친큰맞음 = []
    합친작은맞음 = []
    모든누출 = 0
    정답자리 = {i: 0 for i in range(8)}
    전체통과 = True

    for 번호, 후보씨앗 in enumerate(m325.후보씨앗들):
        문항들 = m325.후보판만들기(기본문항, 후보씨앗)
        for 문항 in 문항들:
            정답자리[문항["answer"]] += 1
            모든누출 += sum(
                문항["source"] * len(낱말들) + 후보 in 직접쌍
                for 후보 in 문항["candidates"]
            )

        큰평가 = m323.평가(큰장, 문항들, 뒤섞기들)
        # 평가기는 뒤섞기 세 행을 고정 계약으로 요구하므로 같은 실제형 배선을
        # 넘긴다. 규모비교에는 작은장의 전체CCTC 행만 사용한다.
        작은평가 = m323.평가(작은장, 문항들, 뒤섞기들)
        후보평가 = m325.후보전용평가(문항들, 낱말들, 순위)
        최강후보 = max(후보평가["accuracy_percent"], key=후보평가["accuracy_percent"].get)
        뒤섞기이름들 = [f"상위32뒤섞기{i + 1}" for i in range(3)]
        최강뒤섞기 = max(뒤섞기이름들, key=큰평가["accuracy_percent"].get)

        큰맞음 = 큰평가["hits"]["전체CCTC"]
        작은맞음 = 작은평가["hits"]["전체CCTC"]
        후보맞음 = 후보평가["hits"][최강후보]
        뒤섞기맞음 = 큰평가["hits"][최강뒤섞기]
        합친큰맞음.extend(큰맞음)
        합친작은맞음.extend(작은맞음)

        규모차이 = 큰평가["accuracy_percent"]["전체CCTC"] - 작은평가["accuracy_percent"]["전체CCTC"]
        후보차이 = 큰평가["accuracy_percent"]["전체CCTC"] - 후보평가["accuracy_percent"][최강후보]
        뒤섞기차이 = 큰평가["accuracy_percent"]["전체CCTC"] - 큰평가["accuracy_percent"][최강뒤섞기]
        후보구간 = 짝붓스트랩(큰맞음, 후보맞음, 327_100 + 번호)
        뒤섞기구간 = 짝붓스트랩(큰맞음, 뒤섞기맞음, 327_200 + 번호)
        씨앗통과 = (
            후보평가["accuracy_percent"][최강후보] <= 18.0
            and 후보차이 >= 10.0 and 후보구간[0] > 0
            and 뒤섞기차이 >= 10.0 and 뒤섞기구간[0] > 0
            and 규모차이 > 0
        )
        전체통과 = 전체통과 and 씨앗통과
        씨앗결과.append({
            "candidate_seed": 후보씨앗,
            "candidate_only": 후보평가["accuracy_percent"],
            "strongest_candidate_only": 최강후보,
            "small_10m": m323.공개평가(작은평가),
            "large_20m": m323.공개평가(큰평가),
            "strongest_deranged": 최강뒤섞기,
            "delta_20m_minus_10m_pp": 규모차이,
            "large_vs_candidate_ci95": 후보구간,
            "large_vs_deranged_ci95": 뒤섞기구간,
            "seed_gate_pass": 씨앗통과,
        })

    합친규모구간 = 짝붓스트랩(합친큰맞음, 합친작은맞음, 327_300)
    최대자리비율 = max(정답자리.values()) / sum(정답자리.values())
    무결성 = {
        "queries_per_seed": len(기본문항),
        "unique_base_groups": len({행["group"] for 행 in 기본문항}),
        "direct_candidate_leaks_all_seeds": 모든누출,
        "answer_positions": 정답자리,
        "max_answer_position_rate": 최대자리비율,
        "address_roundtrip_mismatches": sum(m323.주소복원(a) != w for a, w in zip(주소들, 낱말들)),
        "address_collisions": len(주소들) - len(set(주소들)),
        "derangement": 뒤섞기감사,
    }
    입력통과 = (
        len(기본문항) == 300
        and 무결성["unique_base_groups"] == 300
        and 모든누출 == 0
        and set(정답자리) == set(range(8))
        and all(정답자리[i] > 0 for i in range(8))
        and 최대자리비율 <= 0.17
        and 무결성["address_roundtrip_mismatches"] == 0
        and 무결성["address_collisions"] == 0
    )
    규모통과 = 합친규모구간[0] > 0
    경과 = time.perf_counter() - 시작
    예산통과 = 경과 <= 600.0
    통과 = 입력통과 and 전체통과 and 규모통과 and 예산통과
    판정 = "GLIM3_327P_LEAK_FREE_SCALE_PREFLIGHT_PASS" if 통과 else "GLIM3_327P_LEAK_FREE_SCALE_PREFLIGHT_FAIL"
    결과 = {
        "code_version": 코드버전,
        "verdict": 판정,
        "configuration": {
            "small_bytes": 작은바이트, "large_bytes": 큰바이트,
            "candidate_bin_width": m325.빈도칸폭,
            "queries_per_seed": len(기본문항),
            "candidate_seeds": list(m325.후보씨앗들),
            "backprop_used": False, "float_learning_used": False,
        },
        "assets": 자산,
        "scan": 훑기,
        "small_graph": {
            "raw_pairs": len(연결수["base_pairs"]),
            "positive_edges": 작은장["positive_edges"],
            "total_pairs": 작은장["total_pairs"],
        },
        "large_graph": {"positive_edges": int(큰장["csr"].nnz)},
        "integrity": 무결성,
        "seed_results": 씨앗결과,
        "combined_scale_ci95": 합친규모구간,
        "gates": {
            "input_integrity": 입력통과,
            "all_seed_controls_and_positive_scale": 전체통과,
            "combined_scale_ci_lower_gt_zero": 규모통과,
            "elapsed_le_600s": 예산통과,
        },
        "elapsed_seconds": 경과,
        "claim_boundary": [
            "누출 없는 실제형 10MB→20MB 자료규모 직접발동만 판정한다.",
            "공식 성능상승·자유생성·101 환류·packed-XNOR 실행이 아니다.",
        ],
    }
    출력경로.parent.mkdir(parents=True, exist_ok=True)
    출력경로.write_text(json.dumps(결과, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    진행("VERDICT", verdict=판정, scale_ci=합친규모구간, elapsed=round(경과, 2))
    진행("RESULTS", path=출력경로)
    return 결과


if __name__ == "__main__":
    실행()
