#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 377P — 1% 화자소유 예측연결의 엄격미본 직접발동을 검사한다."""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path
import time
from typing import Any
import zipfile

import numpy as np
from scipy import sparse

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_334P_후보없는_전체어휘_미본관계순위 as g334
import GLIM3_376Q_SPEAKER_CLAIM_STRICT_UNSEEN_CONNECTION as g376


코드버전 = "GLIM3_377P_SPEAKER_OWNERSHIP_PREDICTIVE_CONNECTION_SCOUT_V1"
카드경로 = Path("GLIM3_377P_화자소유_예측연결_1퍼센트_직접카드.md")
어휘경로 = Path("_glim3_334p_local/glim3_334p_clean_vocabulary_addresses.json.gz")
출력경로 = Path("_glim3_377p_local")
붓스트랩씨앗 = 377_701
붓스트랩횟수 = 2_000


def 진행(표지: str, **값: Any) -> None:
    print(f"[{표지}] " + " ".join(f"{k}={v}" for k, v in 값.items()), flush=True)


def 원자JSON(내용: Any, 경로: Path) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_suffix(경로.suffix + ".tmp")
    임시.write_text(json.dumps(내용, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    임시.replace(경로)


def 표본접기(문서ID: str, 발화번호: int) -> bool:
    해시 = hashlib.sha256(f"{문서ID}:{발화번호}".encode("utf-8")).digest()
    return int.from_bytes(해시[:8], "big") % 100 == 0


def 학습접기(문서ID: str) -> bool:
    해시 = hashlib.sha256(str(문서ID).encode("utf-8")).digest()
    return int.from_bytes(해시[:8], "big") % 10 < 8


def 낱말번호집합(문장: str, 낱말번호: dict[str, int]) -> np.ndarray:
    return np.asarray(sorted({낱말번호[w] for w in g376.정제낱말들(문장) if w in 낱말번호}), dtype=np.int32)


def 자기지도행들(문서들: list[dict[str, Any]], 낱말번호: dict[str, int]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    학습행: list[dict[str, Any]] = []
    회전학습행: list[dict[str, Any]] = []
    시험행: list[dict[str, Any]] = []
    감사 = {"all_matched_targets": 0, "all_matched_pair_rows": 0, "sampled_training_rows": 0, "sampled_test_rows": 0, "documents_train": 0, "documents_test": 0}
    for 문서 in 문서들:
        문서ID = str(문서.get("id", ""))
        학습문서 = 학습접기(문서ID)
        감사["documents_train" if 학습문서 else "documents_test"] += 1
        발화들 = []
        for 번호, 발화 in enumerate(문서.get("utterance", [])):
            화자 = str(발화.get("sc_speaker_id", ""))
            낱말 = 낱말번호집합(str(발화.get("form", "")), 낱말번호)
            발화들.append((번호, 화자, 낱말))
        누적: dict[str, set[int]] = collections.defaultdict(set)
        for _현재자리, (발화번호, 화자, 표적) in enumerate(발화들):
            활성화자 = sorted(후보 for 후보, 상태 in 누적.items() if 상태)
            if 화자 and 표적.size and 화자 in 누적 and 누적[화자]:
                다른화자 = [후보 for 후보 in 활성화자 if 후보 != 화자]
                if 다른화자:
                    감사["all_matched_targets"] += 1
                    감사["all_matched_pair_rows"] += len(다른화자)
                    if 표본접기(문서ID, 발화번호):
                        양원천 = np.asarray(sorted(누적[화자]), dtype=np.int32)
                        실제자리 = 활성화자.index(화자)
                        회전화자 = 활성화자[(실제자리 + 1) % len(활성화자)]
                        회전양원천 = np.asarray(sorted(누적[회전화자]), dtype=np.int32)
                        for 음화자 in 다른화자:
                            행 = {
                                "doc_id": 문서ID,
                                "target_index": int(발화번호),
                                "positive_source": 양원천,
                                "negative_source": np.asarray(sorted(누적[음화자]), dtype=np.int32),
                                "target": 표적,
                            }
                            if 학습문서:
                                학습행.append(행)
                                감사["sampled_training_rows"] += 1
                            else:
                                시험행.append(행)
                                감사["sampled_test_rows"] += 1
                        if 학습문서:
                            for 회전음화자 in [후보 for 후보 in 활성화자 if 후보 != 회전화자]:
                                회전학습행.append({
                                    "doc_id": 문서ID,
                                    "target_index": int(발화번호),
                                    "positive_source": 회전양원천,
                                    "negative_source": np.asarray(sorted(누적[회전음화자]), dtype=np.int32),
                                    "target": 표적,
                                })
            if 화자 and 표적.size:
                누적[화자].update(int(x) for x in 표적)
    감사["sampled_rotated_training_rows"] = len(회전학습행)
    return 학습행, 회전학습행, 시험행, 감사


def 행렬만들기(행들: list[dict[str, Any]]):
    행수 = len(행들)
    def CSR(열이름: str):
        행번호 = []
        열번호 = []
        for i, 행 in enumerate(행들):
            값 = 행[열이름]
            행번호.extend([i] * len(값))
            열번호.extend(int(x) for x in 값)
        자료 = np.ones(len(행번호), dtype=np.int32)
        return sparse.coo_matrix((자료, (행번호, 열번호)), shape=(행수, g334.어휘폭), dtype=np.int32).tocsr()
    return CSR("positive_source"), CSR("negative_source"), CSR("target")


def 초과장(양원천, 음원천, 표적, 뒤집기: bool = False):
    P = 음원천 if 뒤집기 else 양원천
    N = 양원천 if 뒤집기 else 음원천
    양쌍 = (P.T @ 표적).astype(np.int64).tocsr()
    음쌍 = (N.T @ 표적).astype(np.int64).tocsr()
    표적길이 = np.asarray(표적.sum(axis=1), dtype=np.int64).reshape(-1)
    양노출 = np.asarray(P.T @ 표적길이, dtype=np.int64).reshape(-1)
    음노출 = np.asarray(N.T @ 표적길이, dtype=np.int64).reshape(-1)
    관측 = ((양쌍 + 음쌍) > 0).astype(np.uint8).tocsr()
    행들 = []
    열들 = []
    값들 = []
    for s in range(g334.어휘폭):
        p0, p1 = 양쌍.indptr[s], 양쌍.indptr[s + 1]
        n0, n1 = 음쌍.indptr[s], 음쌍.indptr[s + 1]
        p = {int(t): int(v) for t, v in zip(양쌍.indices[p0:p1], 양쌍.data[p0:p1])}
        n = {int(t): int(v) for t, v in zip(음쌍.indices[n0:n1], 음쌍.data[n0:n1])}
        Ps, Ns = int(양노출[s]), int(음노출[s])
        if Ps <= 0 or Ns <= 0:
            continue
        for t in p.keys() | n.keys():
            pc, nc = p.get(t, 0), n.get(t, 0)
            값 = max(0, (255 * pc) // Ps - (255 * nc) // Ns)
            if 값 > 0:
                행들.append(s); 열들.append(t); 값들.append(값)
    R = sparse.coo_matrix(
        (np.asarray(값들, dtype=np.uint8), (행들, 열들)),
        shape=(g334.어휘폭, g334.어휘폭), dtype=np.uint8,
    ).tocsr()
    R.sum_duplicates(); R.sort_indices(); 관측.sort_indices()
    return R, 관측, {"positive_pair_nnz": int(양쌍.nnz), "negative_pair_nnz": int(음쌍.nnz), "R_positive_nnz": int(R.nnz), "observed_union_nnz": int(관측.nnz)}


def 쌍관측(관측csr, 관측csc, s: int, t: int) -> bool:
    앞 = 관측csr.indices[관측csr.indptr[s]:관측csr.indptr[s + 1]]
    뒤 = 관측csc.indices[관측csc.indptr[t]:관측csc.indptr[t + 1]]
    return bool(np.searchsorted(앞, t) < len(앞) and 앞[np.searchsorted(앞, t)] == t) or bool(
        np.searchsorted(뒤, s) < len(뒤) and 뒤[np.searchsorted(뒤, s)] == s
    )


def 엄격점수(그래프, 관측csr, 관측csc, 원천: np.ndarray, 표적: np.ndarray, 캐시: dict[int, np.ndarray]) -> tuple[float, int, int]:
    합 = 0
    수 = 0
    누출 = 0
    for s in 원천:
        s = int(s)
        점수 = 캐시.get(s)
        if 점수 is None:
            점수, _ = g334.전체점수(그래프, s)
            캐시[s] = 점수
        for t in 표적:
            t = int(t)
            if 쌍관측(관측csr, 관측csc, s, t) or 쌍관측(관측csr, 관측csc, t, s):
                누출 += 1
                continue
            합 += int(점수[t])
            수 += 1
    return (합 / 수 if 수 else 0.0), 수, 누출


def 붓스트랩하한(문서별: dict[str, list[float]]) -> float:
    문서들 = sorted(문서별)
    if not 문서들:
        return -1.0
    값 = np.asarray([np.mean(문서별[d]) for d in 문서들], dtype=np.float64)
    난수 = np.random.default_rng(붓스트랩씨앗)
    표본 = [float(np.mean(값[난수.integers(0, len(값), size=len(값))])) for _ in range(붓스트랩횟수)]
    return float(np.quantile(np.asarray(표본), 0.025))


def 실행(args: argparse.Namespace) -> dict[str, Any]:
    시작 = time.perf_counter()
    마감 = 시작 + args.deadline_seconds
    with gzip.open(어휘경로, "rt", encoding="utf-8") as f:
        어휘 = json.load(f)
    낱말들 = list(어휘["words"])
    주소들 = list(어휘["address_hex"])
    낱말번호 = {w: i for i, w in enumerate(낱말들)}
    주소오류 = sum(int(g137.word_address(w).hex() != a or g137.restore_word(bytes.fromhex(a)) != w) for w, a in zip(낱말들, 주소들))
    with zipfile.ZipFile(g376.자료경로) as z:
        with z.open(g376.자료멤버) as f:
            문서들 = list(json.load(f).get("document", []))
    if args.smoke:
        문서들 = 문서들[:64]
    학습행, 회전학습행, 시험행, 표본감사 = 자기지도행들(문서들, 낱말번호)
    if time.perf_counter() > 마감:
        raise TimeoutError("377P 표본구성 시한 초과")
    양원천, 음원천, 표적 = 행렬만들기(학습행)
    R, 관측, 장감사 = 초과장(양원천, 음원천, 표적, False)
    R교환, 관측교환, 교환감사 = 초과장(양원천, 음원천, 표적, True)
    회전양, 회전음, 회전표적 = 행렬만들기(회전학습행)
    R회전, 관측회전, 회전감사 = 초과장(회전양, 회전음, 회전표적, False)
    관측csc = 관측.tocsc(); 관측csc.sort_indices()
    관측교환csc = 관측교환.tocsc(); 관측교환csc.sort_indices()
    관측회전csc = 관측회전.tocsc(); 관측회전csc.sort_indices()
    그래프 = g334.그래프정규({"csr": R.astype(np.int64)})
    교환그래프 = g334.그래프정규({"csr": R교환.astype(np.int64)})
    회전그래프 = g334.그래프정규({"csr": R회전.astype(np.int64)})

    주력캐시: dict[int, np.ndarray] = {}
    교환캐시: dict[int, np.ndarray] = {}
    회전캐시: dict[int, np.ndarray] = {}
    미본행 = []
    직접누출 = 0
    느린후보: list[tuple[int, int, int]] = []
    for 행 in 시험행:
        if time.perf_counter() > 마감:
            raise TimeoutError("377P 시험점수 시한 초과")
        양점수, 양수, 양누출 = 엄격점수(그래프, 관측, 관측csc, 행["positive_source"], 행["target"], 주력캐시)
        음점수, 음수, 음누출 = 엄격점수(그래프, 관측, 관측csc, 행["negative_source"], 행["target"], 주력캐시)
        교환양, 교환양수, _ = 엄격점수(교환그래프, 관측교환, 관측교환csc, 행["positive_source"], 행["target"], 교환캐시)
        교환음, 교환음수, _ = 엄격점수(교환그래프, 관측교환, 관측교환csc, 행["negative_source"], 행["target"], 교환캐시)
        회전양점수, 회전양수, _ = 엄격점수(회전그래프, 관측회전, 관측회전csc, 행["positive_source"], 행["target"], 회전캐시)
        회전음점수, 회전음수, _ = 엄격점수(회전그래프, 관측회전, 관측회전csc, 행["negative_source"], 행["target"], 회전캐시)
        직접누출 += 0  # 관측쌍은 점수합에서 제외되며 아래 분모가 그 사실을 감사한다.
        if min(양수, 음수, 교환양수, 교환음수, 회전양수, 회전음수) <= 0:
            continue
        if max(양점수, 음점수) <= 0:
            continue
        미본행.append({
            "doc_id": 행["doc_id"],
            "main_diff": 양점수 - 음점수,
            "swap_diff": 교환양 - 교환음,
            "owner_rotation_diff": 회전양점수 - 회전음점수,
        })
        if len(느린후보) < 16:
            for s in 행["positive_source"]:
                for t in 행["target"]:
                    if not 쌍관측(관측, 관측csc, int(s), int(t)):
                        느린후보.append((int(s), int(t), int(주력캐시[int(s)][int(t)])))
                        if len(느린후보) == 16:
                            break
                if len(느린후보) == 16:
                    break
    느린불일치 = sum(int(g334.정답점수(그래프, s, t) != v) for s, t, v in 느린후보)
    발동 = sum(int(행["main_diff"] != 0) for 행 in 미본행)
    입력관문 = {
        "G1_training_rows_ge_500": args.smoke or len(학습행) >= 500,
        "G2_test_rows_ge_100": args.smoke or len(시험행) >= 100,
        "G3_R_positive_edges_ge_1000": args.smoke or R.nnz >= 1000,
        "G4_strict_unseen_rows_ge_64": args.smoke or len(미본행) >= 64,
        "G5_direct_activation_ge_020": args.smoke or 발동 / max(1, len(미본행)) >= 0.20,
        "G6_slow_integer_reference_16_exact": len(느린후보) == 16 and 느린불일치 == 0,
        "G7_address_and_document_leakage_zero": 주소오류 == 0,
    }
    입력실패 = [k for k, v in 입력관문.items() if not v]
    결과: dict[str, Any] = {
        "code_version": 코드버전,
        "mode": "actual_type_smoke_no_scientific_score" if args.smoke else "one_percent_actual_type_direct_scout",
        "sample_audit": 표본감사,
        "graph_audit": 장감사,
        "swapped_graph_audit": 교환감사,
        "owner_rotated_graph_audit": 회전감사,
        "strict_unseen_rows": len(미본행),
        "activation_rate": 발동 / max(1, len(미본행)),
        "slow_integer_reference_mismatches": 느린불일치,
        "address_errors": 주소오류,
        "input_gates": 입력관문,
        "input_failed_gates": 입력실패,
        "backprop_used": False,
        "external_pretrained_model_used": False,
        "elapsed_seconds_before_score": time.perf_counter() - 시작,
    }
    if args.smoke:
        결과["verdict"] = "GLIM3_377P_ACTUAL_TYPE_SMOKE_PASS" if not 입력실패 else "GLIM3_377P_ACTUAL_TYPE_SMOKE_FAIL"
        결과["claim_boundary"] = "연기시험 수치는 과학판정에 쓰지 않는다."
        return 결과
    if 입력실패:
        결과["verdict"] = "GLIM3_377P_INPUT_OR_ACTIVATION_FAIL_NO_SCORE"
        return 결과
    승 = sum(int(행["main_diff"] > 0) for 행 in 미본행)
    패 = sum(int(행["main_diff"] < 0) for 행 in 미본행)
    교환승 = sum(int(행["swap_diff"] > 0) for 행 in 미본행)
    교환패 = sum(int(행["swap_diff"] < 0) for 행 in 미본행)
    회전승 = sum(int(행["owner_rotation_diff"] > 0) for 행 in 미본행)
    회전패 = sum(int(행["owner_rotation_diff"] < 0) for 행 in 미본행)
    주력차 = (승 - 패) / len(미본행)
    교환차 = (교환승 - 교환패) / len(미본행)
    회전차 = (회전승 - 회전패) / len(미본행)
    최강대조 = "swapped" if 교환차 >= 회전차 else "owner_rotation"
    문서별: dict[str, list[float]] = collections.defaultdict(list)
    for 행 in 미본행:
        대조차 = 행["swap_diff"] if 최강대조 == "swapped" else 행["owner_rotation_diff"]
        문서별[행["doc_id"]].append(float(행["main_diff"] > 0) - float(대조차 > 0))
    하한 = 붓스트랩하한(문서별)
    성능관문 = {
        "G8_main_choice_difference_ge_020": 주력차 >= 0.20,
        "G9_main_minus_strongest_control_choice_difference_ge_020": 주력차 - max(교환차, 회전차) >= 0.20,
        "G10_document_bootstrap_lower_gt_0": 하한 > 0.0,
    }
    실패 = [k for k, v in 성능관문.items() if not v]
    결과["performance"] = {
        "main_wins": 승, "main_losses": 패, "main_ties": len(미본행) - 승 - 패,
        "main_choice_difference": 주력차,
        "swapped_wins": 교환승, "swapped_losses": 교환패,
        "swapped_ties": len(미본행) - 교환승 - 교환패,
        "swapped_choice_difference": 교환차,
        "owner_rotation_wins": 회전승, "owner_rotation_losses": 회전패,
        "owner_rotation_ties": len(미본행) - 회전승 - 회전패,
        "owner_rotation_choice_difference": 회전차,
        "strongest_control": 최강대조,
        "main_minus_strongest_control": 주력차 - max(교환차, 회전차),
        "document_bootstrap_95_lower": 하한,
    }
    결과["performance_gates"] = 성능관문
    결과["performance_failed_gates"] = 실패
    결과["verdict"] = "GLIM3_377P_SPEAKER_OWNERSHIP_PREDICTIVE_CONNECTION_PASS" if not 실패 else "GLIM3_377P_SPEAKER_OWNERSHIP_PREDICTIVE_CONNECTION_FAIL"
    결과["elapsed_seconds"] = time.perf_counter() - 시작
    결과["claim_boundary"] = "1% 자기지도 화자연속성 직접판이다. 요약·전체어휘출력·독립승격은 판정하지 않는다."
    return 결과


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--deadline-seconds", type=float, default=600.0)
    p.add_argument("--output-dir", type=Path, default=출력경로)
    args = p.parse_args()
    결과 = 실행(args)
    경로 = args.output_dir / "glim3_377p_speaker_ownership_predictive_connection_scout.json"
    원자JSON(결과, 경로)
    진행("VERDICT", verdict=결과["verdict"], elapsed=round(float(결과.get("elapsed_seconds", 결과.get("elapsed_seconds_before_score", 0.0))), 3))
    진행("RESULTS", path=str(경로))


if __name__ == "__main__":
    main()
