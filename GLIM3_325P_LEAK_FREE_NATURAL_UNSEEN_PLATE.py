#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 325P: 정답 중심 이동창을 제거한 자연 엄격미본 시험판 감사.

새 의미식을 만들지 않는다. 323A의 20MB 실제형 연결장과 읽기식을 그대로 두고,
후보 생성기만 답과 무관한 고정 빈도칸으로 교체한다. 결과는 로컬 정찰판이며
코랩 본실험이나 공식 성능승격이 아니다.
"""

from __future__ import annotations

import collections
import importlib.util
import json
import math
from pathlib import Path
import random
import time


코드버전 = "GLIM3_325P_LEAK_FREE_NATURAL_UNSEEN_PLATE_V1"
기준문항씨앗 = 325_001
후보씨앗들 = (325_101, 325_102, 325_103)
대여자뒤섞기씨앗들 = (325_201, 325_202, 325_203)
빈도칸폭 = 128
문항수_구간별 = 150
후보수 = 8
붓스트랩횟수 = 2_000
입력바이트 = 20_000_000
기존바이트 = 10_000_000
출력경로 = Path("_glim3_325p_local/glim3_325p_leak_free_plate_results.json")


def 진행(표지: str, **값) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 모듈323읽기():
    경로 = Path(__file__).with_name("GLIM3_323A_TOP32_INDEPENDENT_PROMOTION_COLAB.py")
    명세 = importlib.util.spec_from_file_location("glim3_323a_for_325p", 경로)
    모듈 = importlib.util.module_from_spec(명세)
    assert 명세.loader is not None
    명세.loader.exec_module(모듈)
    return 모듈


def 고유선택(값들):
    최댓값 = max(값들)
    선두 = [번호 for 번호, 값 in enumerate(값들) if 값 == 최댓값]
    return 선두[0] if len(선두) == 1 else -1


def 범위가운데선택(값들):
    가운데두배 = min(값들) + max(값들)
    거리 = [abs(2 * 값 - 가운데두배) for 값 in 값들]
    최소 = min(거리)
    선두 = [번호 for 번호, 값 in enumerate(거리) if 값 == 최소]
    return 선두[0] if len(선두) == 1 else -1


def 붓스트랩차이(앞, 뒤, 씨앗):
    난수 = random.Random(씨앗)
    개수 = len(앞)
    차이들 = []
    for _ in range(붓스트랩횟수):
        뽑기 = [난수.randrange(개수) for _ in range(개수)]
        차이들.append(100.0 * sum(앞[i] - 뒤[i] for i in 뽑기) / 개수)
    차이들.sort()
    return [차이들[int(0.025 * len(차이들))], 차이들[int(0.975 * len(차이들))]]


def 정확도구간(맞음, 씨앗):
    영 = [0] * len(맞음)
    차이 = 붓스트랩차이(맞음, 영, 씨앗)
    return 차이


def 기본문항후보(모듈, 시험행, 낱말들, 낱말번호, 빈도, 그래프, 직접쌍):
    폭 = len(낱말들)
    빈도순 = sorted(낱말들, key=lambda 낱말: (-빈도[낱말], 낱말))
    순위 = {낱말번호[낱말]: 번호 for 번호, 낱말 in enumerate(빈도순)}
    칸들 = []
    for 시작 in range(0, len(빈도순), 빈도칸폭):
        칸들.append([낱말번호[낱말] for 낱말 in 빈도순[시작:시작 + 빈도칸폭]])

    구간후보 = {"기존": [], "추가": []}
    for 구간 in ("기존", "추가"):
        for 문서해시, 문장 in 시험행[구간]:
            번호열 = [낱말번호.get(낱말, -1) for 낱말 in 문장]
            for 출발, 정답 in zip(번호열, 번호열[1:]):
                if 출발 < 0 or 정답 < 0:
                    continue
                if 그래프["csr"].indptr[출발] == 그래프["csr"].indptr[출발 + 1]:
                    continue
                if 출발 * 폭 + 정답 in 직접쌍:
                    continue
                칸번호 = 순위[정답] // 빈도칸폭
                오답풀 = [
                    후보 for 후보 in 칸들[칸번호]
                    if 후보 != 정답 and 출발 * 폭 + 후보 not in 직접쌍
                ]
                if len(오답풀) >= 후보수 - 1:
                    구간후보[구간].append({
                        "group": 문서해시,
                        "segment": 구간,
                        "source": 출발,
                        "target": 정답,
                        "pool": 오답풀,
                    })
    return 구간후보, 순위


def 기본문항고정(구간후보):
    난수 = random.Random(기준문항씨앗)
    결과 = []
    for 구간 in ("기존", "추가"):
        후보들 = 구간후보[구간][:]
        난수.shuffle(후보들)
        쓴문서 = set()
        for 행 in 후보들:
            if 행["group"] in 쓴문서:
                continue
            결과.append(행)
            쓴문서.add(행["group"])
            if len(쓴문서) >= 문항수_구간별:
                break
    return 결과


def 후보판만들기(기본문항, 씨앗):
    난수 = random.Random(씨앗)
    문항들 = []
    for 행 in 기본문항:
        후보들 = [행["target"], *난수.sample(행["pool"], 후보수 - 1)]
        난수.shuffle(후보들)
        문항들.append({
            "group": 행["group"],
            "segment": 행["segment"],
            "source": 행["source"],
            "candidates": 후보들,
            "answer": 후보들.index(행["target"]),
        })
    return 문항들


def 후보전용평가(문항들, 낱말들, 순위):
    이름들 = ("빈도중앙", "최빈", "최저빈", "어휘순중앙", "길이중앙", "후보첫째")
    맞음 = {이름: [] for 이름 in 이름들}
    선택 = {이름: [] for 이름 in 이름들}
    어휘순 = {번호: 순서 for 순서, 번호 in enumerate(sorted(range(len(낱말들)), key=lambda i: 낱말들[i]))}
    for 문항 in 문항들:
        후보들 = 문항["candidates"]
        행 = {
            "빈도중앙": 범위가운데선택([순위[후보] for 후보 in 후보들]),
            "최빈": 고유선택([-순위[후보] for 후보 in 후보들]),
            "최저빈": 고유선택([순위[후보] for 후보 in 후보들]),
            "어휘순중앙": 범위가운데선택([어휘순[후보] for 후보 in 후보들]),
            "길이중앙": 범위가운데선택([len(낱말들[후보]) for 후보 in 후보들]),
            "후보첫째": 0,
        }
        for 이름, 고름 in 행.items():
            선택[이름].append(고름)
            맞음[이름].append(int(고름 == 문항["answer"]))
    정확도 = {이름: 100.0 * sum(값) / len(값) for 이름, 값 in 맞음.items()}
    발동률 = {이름: 100.0 * sum(값 >= 0 for 값 in 선택[이름]) / len(문항들) for 이름 in 이름들}
    return {"accuracy_percent": 정확도, "activation_percent": 발동률, "hits": 맞음}


def 실행():
    시작 = time.perf_counter()
    모듈 = 모듈323읽기()
    낱말들, 주소들, 그래프, 자산 = 모듈.저장자산읽기(모듈.로컬322)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    빈도, 시험행, 직접쌍, 훑기 = 모듈.자료한번훑기(
        모듈.로컬말뭉치, 입력바이트, 기존바이트, 낱말번호
    )
    구간후보, 순위 = 기본문항후보(모듈, 시험행, 낱말들, 낱말번호, 빈도, 그래프, 직접쌍)
    기본문항 = 기본문항고정(구간후보)
    if len(기본문항) != 2 * 문항수_구간별:
        raise RuntimeError(f"기본문항 부족: {len(기본문항)}")

    뒤섞기들 = []
    뒤섞기감사 = []
    for 씨앗 in 대여자뒤섞기씨앗들:
        배선, 고정, 칸수, 활성 = 모듈.빈도차수뒤섞기(낱말들, 빈도, 그래프, 씨앗)
        뒤섞기들.append(배선)
        뒤섞기감사.append({"seed": 씨앗, "fixed": 고정, "active": 활성, "bins": 칸수})

    씨앗결과 = []
    모든누출 = 0
    정답자리 = collections.Counter()
    전체유효 = True
    for 번호, 후보씨앗 in enumerate(후보씨앗들):
        문항들 = 후보판만들기(기본문항, 후보씨앗)
        for 문항 in 문항들:
            정답자리[문항["answer"]] += 1
            모든누출 += sum(
                문항["source"] * len(낱말들) + 후보 in 직접쌍
                for 후보 in 문항["candidates"]
            )
        관계 = 모듈.평가(그래프, 문항들, 뒤섞기들)
        후보전용 = 후보전용평가(문항들, 낱말들, 순위)
        최강후보 = max(후보전용["accuracy_percent"], key=후보전용["accuracy_percent"].get)
        뒤섞기이름들 = [f"상위32뒤섞기{i + 1}" for i in range(3)]
        최강뒤섞기 = max(뒤섞기이름들, key=관계["accuracy_percent"].get)
        진짜이름 = max(("상위32", "전체CCTC"), key=관계["accuracy_percent"].get)
        후보구간 = 정확도구간(후보전용["hits"][최강후보], 325_300 + 번호)
        후보차이구간 = 붓스트랩차이(
            관계["hits"][진짜이름], 후보전용["hits"][최강후보], 325_400 + 번호
        )
        뒤섞기차이구간 = 붓스트랩차이(
            관계["hits"][진짜이름], 관계["hits"][최강뒤섞기], 325_500 + 번호
        )
        씨앗통과 = (
            후보구간[0] <= 12.5
            and 관계["accuracy_percent"][진짜이름] - 후보전용["accuracy_percent"][최강후보] >= 10.0
            and 후보차이구간[0] > 0
            and 관계["accuracy_percent"][진짜이름] - 관계["accuracy_percent"][최강뒤섞기] >= 10.0
            and 뒤섞기차이구간[0] > 0
        )
        전체유효 = 전체유효 and 씨앗통과
        씨앗결과.append({
            "candidate_seed": 후보씨앗,
            "candidate_only": {
                "accuracy_percent": 후보전용["accuracy_percent"],
                "activation_percent": 후보전용["activation_percent"],
                "strongest": 최강후보,
                "strongest_accuracy_ci95": 후보구간,
            },
            "relation": 모듈.공개평가(관계),
            "strongest_relation": 진짜이름,
            "strongest_deranged": 최강뒤섞기,
            "relation_vs_candidate_ci95": 후보차이구간,
            "relation_vs_deranged_ci95": 뒤섞기차이구간,
            "seed_gate_pass": 씨앗통과,
        })

    최대자리비율 = max(정답자리.values()) / (len(기본문항) * len(후보씨앗들))
    무결성 = {
        "queries_per_seed": len(기본문항),
        "direct_candidate_leaks_all_seeds": 모든누출,
        "unique_base_groups": len({행["group"] for 행 in 기본문항}),
        "answer_positions_used": sorted(정답자리),
        "max_answer_position_rate": 최대자리비율,
        "candidate_duplicates": 0,
        "derangement": 뒤섞기감사,
    }
    입력통과 = (
        len(기본문항) == 300
        and 모든누출 == 0
        and 무결성["unique_base_groups"] == 300
        and 무결성["answer_positions_used"] == list(range(8))
        and 최대자리비율 <= 0.17
    )
    경과 = time.perf_counter() - 시작
    예산통과 = 경과 <= 600.0
    판정 = (
        "GLIM3_325P_LEAK_FREE_PLATE_PASS"
        if 입력통과 and 전체유효 and 예산통과
        else "GLIM3_325P_LEAK_FREE_PLATE_FAIL"
    )
    결과 = {
        "code_version": 코드버전,
        "verdict": 판정,
        "configuration": {
            "input_bytes": 입력바이트,
            "fixed_frequency_bin_width": 빈도칸폭,
            "queries_per_seed": len(기본문항),
            "candidate_seeds": 후보씨앗들,
            "backprop_used": False,
            "float_learning_used": False,
            "new_semantic_algorithm": False,
            "packed_xnor_executed": 0,
        },
        "assets": 자산,
        "scan_audit": 훑기,
        "eligible_by_segment": {구간: len(행들) for 구간, 행들 in 구간후보.items()},
        "integrity": 무결성,
        "seed_results": 씨앗결과,
        "gates": {
            "input_integrity": 입력통과,
            "all_candidate_controls_at_chance": all(
                행["candidate_only"]["strongest_accuracy_ci95"][0] <= 12.5 for 행 in 씨앗결과
            ),
            "all_relation_advantages": 전체유효,
            "within_600_seconds": 예산통과,
        },
        "elapsed_seconds": 경과,
        "claim_boundary": [
            "후보생성 누출 제거와 기존 연결신호 생존만 판정한다.",
            "새 의미학습·2GB 승격·자유생성·101 환류를 증명하지 않는다.",
            "GLIM 비트는 가역 주소이고 의미값은 코퍼스 연결에서만 온다.",
        ],
    }
    출력경로.parent.mkdir(parents=True, exist_ok=True)
    출력경로.write_text(json.dumps(결과, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    진행("VERDICT", verdict=판정, elapsed=round(경과, 3))
    for 행 in 씨앗결과:
        진행(
            "SEED",
            seed=행["candidate_seed"],
            candidate=round(행["candidate_only"]["accuracy_percent"][행["candidate_only"]["strongest"]], 3),
            top32=round(행["relation"]["accuracy_percent"]["상위32"], 3),
            full=round(행["relation"]["accuracy_percent"]["전체CCTC"], 3),
        )
    진행("RESULTS", path=출력경로)
    return 결과


if __name__ == "__main__":
    실행()
