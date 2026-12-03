#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 376Q — 동결 CCTC가 엄격미본 요약을 모든 문서 화자 중 귀속하는지 잰다.

이 판은 학습판이 아니다. 365R의 exact 겹침핵만 334P의 동결 정수 CCTC 순위핵으로
교체하는 1회성 정보관문이다. 입력·직접발동 관문을 닫기 전에는 정답 화자표지를
채점하지 않는다.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any
import zipfile

import numpy as np
from scipy import sparse

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_334P_후보없는_전체어휘_미본관계순위 as g334


코드버전 = "GLIM3_376Q_SPEAKER_CLAIM_STRICT_UNSEEN_CONNECTION_V1"
카드경로 = Path("GLIM3_376Q_화자주장_엄격미본연결_직접카드.md")
자료경로 = Path(r"D:\COPURS_말뭉치\NIKL Cooperative Dialogue Summary Corpus 2025.zip")
자료멤버 = "SDSC2502601230(구축).json"
예상자료해시 = "0864fb8771c9bcc6ab55e8ea008a12aad1e5c083ae448407aac8707d9b224eef"
어휘경로 = Path("_glim3_334p_local/glim3_334p_clean_vocabulary_addresses.json.gz")
장경로 = Path("_glim3_334p_local/glim3_334p_20m_cctc_csr.npz")
결과경로 = Path("_glim3_376q_local")
원천뒤섞기씨앗들 = (376_101, 376_102, 376_103)
붓스트랩씨앗 = 376_701
붓스트랩횟수 = 2_000
묶음폭 = 64


def 진행(표지: str, **값: Any) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 조각 in iter(lambda: 손잡이.read(1 << 20), b""):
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


def 정제낱말들(문자열: str) -> list[str]:
    결과: list[str] = []
    for 토막 in str(문자열).split():
        낱말 = "".join(글자 for 글자 in 토막 if "가" <= 글자 <= "힣")
        if 낱말:
            결과.append(낱말)
    return 결과


def 정규문장해시(낱말들: list[str]) -> str:
    return hashlib.sha256(" ".join(낱말들).encode("utf-8")).hexdigest()


def 말뭉치직접장과감사(
    경로: Path,
    낱말번호: dict[str, int],
    마감: float,
) -> tuple[np.ndarray, Any, Any, set[str], dict[str, int]]:
    """334P의 20MB 완전행·1% 시험접기 계약으로 빈도와 원시 직접쌍을 재현한다."""
    빈도 = np.zeros(g334.어휘폭, dtype=np.int64)
    쌍열쇠: set[int] = set()
    문서해시들: set[bytes] = set()
    읽은바이트 = 원시행 = 중복 = 학습문서 = 시험문서 = 0
    잘림제외 = 0
    with 경로.open("rb") as 손잡이:
        while 읽은바이트 < g334.큰바이트:
            if time.perf_counter() > 마감:
                raise TimeoutError("376Q 말뭉치 직접장 재현 시한 초과")
            시작 = 읽은바이트
            원시 = 손잡이.readline()
            if not 원시:
                break
            끝 = 시작 + len(원시)
            if 끝 > g334.큰바이트:
                잘림제외 += 1
                break
            읽은바이트 = 끝
            원시행 += 1
            해석 = g334.한글낱말들과위치(원시)
            if 해석 is None:
                continue
            낱말들, _ = 해석
            문서해시 = g334.정규해시(낱말들)
            if 문서해시 in 문서해시들:
                중복 += 1
                continue
            문서해시들.add(문서해시)
            if g334.시험접기(문서해시):
                시험문서 += 1
                continue
            번호열 = [낱말번호.get(낱말, -1) for 낱말 in 낱말들]
            유효 = np.asarray([번호 for 번호 in 번호열 if 번호 >= 0], dtype=np.int32)
            if 유효.size:
                np.add.at(빈도, 유효, 1)
            for 출발, 도착 in zip(번호열, 번호열[1:]):
                if 출발 >= 0 and 도착 >= 0:
                    쌍열쇠.add(int(출발) * g334.어휘폭 + int(도착))
            학습문서 += 1
    열쇠 = np.fromiter(쌍열쇠, dtype=np.int64, count=len(쌍열쇠))
    출발 = (열쇠 // g334.어휘폭).astype(np.int32)
    도착 = (열쇠 % g334.어휘폭).astype(np.int32)
    값 = np.ones(len(열쇠), dtype=np.uint8)
    원시csr = sparse.coo_matrix(
        (값, (출발, 도착)), shape=(g334.어휘폭, g334.어휘폭), dtype=np.uint8
    ).tocsr()
    원시csr.sort_indices()
    원시csc = 원시csr.tocsc()
    원시csc.sort_indices()
    감사 = {
        "raw_lines": 원시행,
        "bytes_read": 읽은바이트,
        "duplicates_removed": 중복,
        "training_documents": 학습문서,
        "test_documents": 시험문서,
        "unique_document_hashes": len(문서해시들),
        "raw_direct_pairs": int(원시csr.nnz),
        "large_boundary_truncated_documents_excluded": 잘림제외,
    }
    return 빈도, 원시csr, 원시csc, {값.hex() for 값 in 문서해시들}, 감사


def 화자상태와질의(
    문서들: list[dict[str, Any]],
    낱말번호: dict[str, int],
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any], set[str]]:
    """특징과 정답표지를 서로 다른 배열에 만든다. 점수 개봉 전에는 labels를 읽지 않는다."""
    특징들: list[dict[str, Any]] = []
    정답표지들: list[str] = []
    평가문장해시: set[str] = set()
    감사: dict[str, Any] = {
        "documents": len(문서들),
        "documents_with_more_than_two_speakers": 0,
        "candidate_speaker_counts": collections.Counter(),
        "raw_summary_queries": {"SC1": 0, "SC2": 0},
        "novel_unique_targets": {"SC1": 0, "SC2": 0},
        "in_vocabulary_novel_targets": {"SC1": 0, "SC2": 0},
        "excluded_contract_rows": {"SC1": 0, "SC2": 0},
    }
    for 문서 in 문서들:
        문서ID = str(문서.get("id", ""))
        화자낱말: dict[str, set[str]] = {}
        화자토큰수: dict[str, int] = {}
        화자발화수: dict[str, int] = {}
        for 발화 in 문서.get("utterance", []):
            화자 = str(발화.get("sc_speaker_id", ""))
            if not 화자:
                continue
            낱말들 = 정제낱말들(str(발화.get("form", "")))
            if 낱말들:
                평가문장해시.add(정규문장해시(낱말들))
            화자낱말.setdefault(화자, set()).update(낱말들)
            화자토큰수[화자] = 화자토큰수.get(화자, 0) + len(낱말들)
            화자발화수[화자] = 화자발화수.get(화자, 0) + 1
        화자들 = sorted(화자낱말)
        if len(화자들) < 2:
            continue
        if len(화자들) > 2:
            감사["documents_with_more_than_two_speakers"] += 1
        감사["candidate_speaker_counts"][str(len(화자들))] += 1
        전체낱말 = set().union(*(화자낱말[화자] for 화자 in 화자들))
        원천번호 = {
            화자: np.asarray(
                sorted({낱말번호[낱말] for 낱말 in 화자낱말[화자] if 낱말 in 낱말번호}),
                dtype=np.int32,
            )
            for 화자 in 화자들
        }
        for 팔 in ("SC1", "SC2"):
            for 소주제번호, 소주제 in enumerate(문서.get(팔, {}).get("sub_topic", [])):
                요약행들 = list(소주제.get("speaker_summary", []))
                if len(요약행들) != 2:
                    감사["excluded_contract_rows"][팔] += 1
                    continue
                요약화자들 = [str(행.get("sc_speaker_id", "")) for 행 in 요약행들]
                요약문장들 = [str(행.get("summary", "")) for 행 in 요약행들]
                if (
                    not all(요약화자들)
                    or 요약화자들[0] == 요약화자들[1]
                    or any("(없음)" in 문장 for 문장 in 요약문장들)
                    or any(화자 not in 화자낱말 for 화자 in 요약화자들)
                ):
                    감사["excluded_contract_rows"][팔] += 1
                    continue
                요약낱말들 = [정제낱말들(문장) for 문장 in 요약문장들]
                if not all(요약낱말들):
                    감사["excluded_contract_rows"][팔] += 1
                    continue
                for 문장낱말 in 요약낱말들:
                    평가문장해시.add(정규문장해시(문장낱말))
                for 요약자리, (정답화자, 문장낱말) in enumerate(zip(요약화자들, 요약낱말들)):
                    남은낱말 = sorted(set(문장낱말) - 전체낱말)
                    목표번호 = np.asarray(
                        sorted({낱말번호[낱말] for 낱말 in 남은낱말 if 낱말 in 낱말번호}),
                        dtype=np.int32,
                    )
                    감사["raw_summary_queries"][팔] += 1
                    감사["novel_unique_targets"][팔] += len(남은낱말)
                    감사["in_vocabulary_novel_targets"][팔] += len(목표번호)
                    if 목표번호.size == 0:
                        continue
                    특징들.append({
                        "query_id": f"{팔}:{문서ID}:{소주제번호}:{요약자리}",
                        "arm": 팔,
                        "doc_id": 문서ID,
                        "speakers": tuple(화자들),
                        "source_ids": 원천번호,
                        "source_token_counts": {화자: int(화자토큰수[화자]) for 화자 in 화자들},
                        "source_utterance_counts": {화자: int(화자발화수[화자]) for 화자 in 화자들},
                        "target_ids": 목표번호,
                    })
                    정답표지들.append(정답화자)
    감사["candidate_speaker_counts"] = dict(감사["candidate_speaker_counts"])
    return 특징들, 정답표지들, 감사, 평가문장해시


def 직접원천번호(원시csr, 원시csc, 표적: int) -> np.ndarray:
    앞 = 원시csc.indices[원시csc.indptr[표적]:원시csc.indptr[표적 + 1]]
    뒤 = 원시csr.indices[원시csr.indptr[표적]:원시csr.indptr[표적 + 1]]
    return np.unique(np.concatenate((앞, 뒤, np.asarray([표적], dtype=np.int32))))


def 동점중간백분위(값들: np.ndarray) -> np.ndarray:
    결과 = np.zeros(값들.shape, dtype=np.float32)
    양수자리 = np.flatnonzero(값들 > 0)
    if 양수자리.size == 0:
        return 결과
    양수값 = 값들[양수자리]
    정렬 = np.sort(양수값)
    왼쪽 = np.searchsorted(정렬, 양수값, side="left")
    오른쪽 = np.searchsorted(정렬, 양수값, side="right")
    결과[양수자리] = (왼쪽 + 오른쪽 + 1).astype(np.float64) / (2.0 * len(정렬))
    return 결과


def 유일승자(점수: np.ndarray) -> int:
    if 점수.size == 0 or not np.isfinite(점수).all():
        return -1
    최대 = float(np.max(점수))
    자리 = np.flatnonzero(점수 == 최대)
    return int(자리[0]) if len(자리) == 1 else -1


def 문서묶음하한(문서별차이: dict[str, list[float]], 횟수: int, 씨앗: int) -> float:
    문서들 = sorted(문서별차이)
    if not 문서들:
        return -1.0
    문서평균 = np.asarray([np.mean(문서별차이[문서]) for 문서 in 문서들], dtype=np.float64)
    난수 = np.random.default_rng(씨앗)
    표본 = np.empty(횟수, dtype=np.float64)
    for 반복 in range(횟수):
        자리 = 난수.integers(0, len(문서들), size=len(문서들))
        표본[반복] = float(np.mean(문서평균[자리]))
    return float(np.quantile(표본, 0.025))


def 실행(args: argparse.Namespace) -> dict[str, Any]:
    시작 = time.perf_counter()
    마감 = 시작 + float(args.deadline_seconds)
    if 파일해시(자료경로) != 예상자료해시:
        raise RuntimeError("협력대화요약 구축본 SHA 불일치")
    기초접두해시 = g334.접두해시(g334.기본말뭉치, g334.큰바이트)
    if 기초접두해시 != g334.예상20MB해시:
        raise RuntimeError("기초말뭉치 20MB 완전행 접두 SHA 불일치")
    with gzip.open(어휘경로, "rt", encoding="utf-8") as 손잡이:
        어휘꾸러미 = json.load(손잡이)
    낱말들 = list(어휘꾸러미["words"])
    주소16 = list(어휘꾸러미["address_hex"])
    if len(낱말들) != g334.어휘폭 or len(set(낱말들)) != g334.어휘폭:
        raise RuntimeError("334P 어휘계약 위반")
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    주소오류 = 0
    주소충돌 = len(set(주소16)) != len(주소16)
    for 낱말, 주소hex in zip(낱말들, 주소16):
        주소 = bytes.fromhex(주소hex)
        주소오류 += int(g137.word_address(낱말) != 주소 or g137.restore_word(주소) != 낱말)
    if 주소오류 or 주소충돌:
        raise RuntimeError("334P exact GLIM 주소계약 위반")

    빈도, 원시csr, 원시csc, 기초해시들, 스캔감사 = 말뭉치직접장과감사(
        g334.기본말뭉치, 낱말번호, 마감
    )
    if 스캔감사["raw_direct_pairs"] != 694_682:
        raise RuntimeError(f"334P 원시 직접쌍 재현 불일치: {스캔감사['raw_direct_pairs']}")
    동결원본 = sparse.load_npz(장경로).astype(np.int64).tocsr()
    그래프 = g334.그래프정규({"csr": 동결원본})
    if 그래프["csr"].shape != (g334.어휘폭, g334.어휘폭) or 그래프["csr"].nnz != 689_405:
        raise RuntimeError("334P 동결 양수장 계약 불일치")

    with zipfile.ZipFile(자료경로) as 압축:
        with 압축.open(자료멤버) as 손잡이:
            문서들 = list(json.load(손잡이).get("document", []))
    if args.smoke:
        문서들 = 문서들[:8]
    특징들, 정답표지들, 질의감사, 평가해시들 = 화자상태와질의(문서들, 낱말번호)
    해시중복 = len(기초해시들 & 평가해시들)
    if len(특징들) != len(정답표지들):
        raise RuntimeError("특징/정답 분리계약 위반")

    사용원천 = sorted({int(x) for 질의 in 특징들 for 원천 in 질의["source_ids"].values() for x in 원천})
    배선들 = []
    배선감사 = []
    for 씨앗 in 원천뒤섞기씨앗들:
        배선, 감사 = g334.출발뒤섞기만들기(빈도, 그래프, 씨앗)
        이동률 = float(np.mean(배선[np.asarray(사용원천, dtype=np.int32)] != np.asarray(사용원천, dtype=np.int32))) if 사용원천 else 0.0
        배선들.append(배선)
        배선감사.append({"seed": 씨앗, "used_source_move_rate": 이동률, **감사})

    표적질의: dict[int, list[int]] = collections.defaultdict(list)
    for 질의번호, 질의 in enumerate(특징들):
        for 표적 in 질의["target_ids"]:
            표적질의[int(표적)].append(질의번호)
    모든표적 = sorted(표적질의)
    if args.smoke:
        모든표적 = 모든표적[: min(32, len(모든표적))]
        허용 = set(모든표적)
        for 질의 in 특징들:
            질의["target_ids"] = np.asarray([x for x in 질의["target_ids"] if int(x) in 허용], dtype=np.int32)
        표적질의 = collections.defaultdict(list)
        for 질의번호, 질의 in enumerate(특징들):
            for 표적 in 질의["target_ids"]:
                표적질의[int(표적)].append(질의번호)

    주력누적 = [np.zeros(len(질의["speakers"]), dtype=np.float64) for 질의 in 특징들]
    대조누적 = [
        [np.zeros(len(질의["speakers"]), dtype=np.float64) for 질의 in 특징들]
        for _ in 배선들
    ]
    지지표적수 = np.zeros(len(특징들), dtype=np.int32)
    느린참조후보: list[tuple[int, int, int]] = []
    C = 그래프["csr"]
    CE = C[:, 그래프["eligible"]]
    # 334P 공유상태는 C C^T를 만든 뒤 출발점 자신의 상태 z_s[s]를 0으로 만든다.
    # 묶음 행렬곱에서도 그 대각 자기기여를 정확히 빼야 같은 정수식이다.
    자기상태 = np.asarray(CE.multiply(CE).sum(axis=1), dtype=np.int64).reshape(-1)
    for 묶음시작 in range(0, len(모든표적), 묶음폭):
        if time.perf_counter() > 마감:
            raise TimeoutError("376Q CCTC 묶음점수 시한 초과")
        묶음 = 모든표적[묶음시작:묶음시작 + 묶음폭]
        B = CE.T @ C[:, 묶음]
        M = CE @ B
        if sparse.issparse(M):
            M = M.toarray()
        M = np.asarray(M, dtype=np.int64)
        M -= 자기상태.reshape(-1, 1) * C[:, 묶음].toarray().astype(np.int64, copy=False)
        for 자리, 표적 in enumerate(묶음):
            원점수 = M[:, 자리]
            if len(느린참조후보) < 16:
                for 원천 in 사용원천[: min(16 - len(느린참조후보), len(사용원천))]:
                    느린참조후보.append((int(원천), int(표적), int(원점수[원천])))
            점수 = 원점수.copy()
            점수[직접원천번호(원시csr, 원시csc, int(표적))] = 0
            순위 = 동점중간백분위(점수)
            for 질의번호 in 표적질의[int(표적)]:
                질의 = 특징들[질의번호]
                화자들 = 질의["speakers"]
                한표적 = np.asarray([
                    float(np.mean(순위[질의["source_ids"][화자]])) if len(질의["source_ids"][화자]) else 0.0
                    for 화자 in 화자들
                ])
                if float(np.max(한표적)) <= 0.0:
                    continue
                주력누적[질의번호] += 한표적
                for 대조번호, 배선 in enumerate(배선들):
                    대조누적[대조번호][질의번호] += np.asarray([
                        float(np.mean(순위[배선[질의["source_ids"][화자]]])) if len(질의["source_ids"][화자]) else 0.0
                        for 화자 in 화자들
                    ])
                지지표적수[질의번호] += 1
        진행("CCTC", targets_done=min(묶음시작 + 묶음폭, len(모든표적)), targets_total=len(모든표적))

    느린불일치 = sum(
        int(g334.정답점수(그래프, 원천, 표적) != 기대)
        for 원천, 표적, 기대 in 느린참조후보
    )
    유효질의 = [번호 for 번호, 수 in enumerate(지지표적수) if 수 > 0]
    유효팔수 = {팔: sum(int(특징들[번호]["arm"] == 팔) for 번호 in 유효질의) for 팔 in ("SC1", "SC2")}
    발동팔수 = {팔: 0 for 팔 in ("SC1", "SC2")}
    for 번호 in 유효질의:
        점수 = 주력누적[번호] / int(지지표적수[번호])
        발동팔수[특징들[번호]["arm"]] += int(유일승자(점수) >= 0)
    발동률 = {팔: 발동팔수[팔] / max(1, 유효팔수[팔]) for 팔 in ("SC1", "SC2")}
    어휘피복률 = {
        팔: 질의감사["in_vocabulary_novel_targets"][팔] / max(1, 질의감사["novel_unique_targets"][팔])
        for 팔 in ("SC1", "SC2")
    }

    입력관문 = {
        "G1_actual_types_and_graph_contract": (
            스캔감사["raw_direct_pairs"] == 694_682
            and 그래프["csr"].nnz == 689_405
            and 주소오류 == 0
            and not 주소충돌
        ),
        "G2_each_arm_valid_queries_ge_256": args.smoke or all(유효팔수[팔] >= 256 for 팔 in ("SC1", "SC2")),
        "G3_each_arm_direct_activation_ge_020": args.smoke or all(발동률[팔] >= 0.20 for 팔 in ("SC1", "SC2")),
        "G4_each_arm_vocab_coverage_ge_020": args.smoke or all(어휘피복률[팔] >= 0.20 for 팔 in ("SC1", "SC2")),
        "G5_all_source_derangements_move_ge_095": all(감사["used_source_move_rate"] >= 0.95 for 감사 in 배선감사),
        "G6_slow_integer_reference_exact": 느린불일치 == 0 and len(느린참조후보) == 16,
        "G7_no_base_evaluation_sentence_hash_overlap": 해시중복 == 0,
    }
    입력실패 = [이름 for 이름, 통과 in 입력관문.items() if not 통과]
    기본결과: dict[str, Any] = {
        "code_version": 코드버전,
        "mode": "actual_type_smoke_no_scientific_score" if args.smoke else "opened_development_information_gate",
        "code_sha256": 파일해시(Path(__file__)),
        "card_sha256": 파일해시(카드경로),
        "corpus_prefix_20mb_sha256": 기초접두해시,
        "dialogue_sha256": 파일해시(자료경로),
        "vocabulary_sha256": 파일해시(어휘경로),
        "graph_sha256": 파일해시(장경로),
        "scan_audit": 스캔감사,
        "query_audit": 질의감사,
        "strict_unseen_target_count": len(모든표적),
        "valid_queries_by_arm": 유효팔수,
        "activation_rates_by_arm": 발동률,
        "vocabulary_coverage_by_arm": 어휘피복률,
        "source_derangement_audit": 배선감사,
        "sentence_hash_overlap": 해시중복,
        "slow_integer_reference_mismatches": 느린불일치,
        "input_gates": 입력관문,
        "input_failed_gates": 입력실패,
        "elapsed_seconds_before_labels": time.perf_counter() - 시작,
        "peak_rss_proxy_bytes": 현재메모리(),
        "backprop_used": False,
        "float_learning_used": False,
        "external_pretrained_model_used": False,
    }
    if args.smoke:
        기본결과["verdict"] = "GLIM3_376Q_ACTUAL_TYPE_SMOKE_PASS" if not 입력실패 else "GLIM3_376Q_ACTUAL_TYPE_SMOKE_FAIL"
        기본결과["claim_boundary"] = "연기시험 수치는 과학판정에 쓰지 않는다."
        return 기본결과
    if 입력실패:
        기본결과["verdict"] = "GLIM3_376Q_INPUT_OR_ACTIVATION_FAIL_NO_LABEL_SCORE"
        기본결과["claim_boundary"] = "정답표지를 열지 않았으므로 성능 주장은 없다."
        return 기본결과

    # 여기서 처음 정답 화자표지를 읽는다.
    팔행: dict[str, list[dict[str, Any]]] = {"SC1": [], "SC2": []}
    대조이름 = [f"source_derangement_{번호 + 1}" for 번호 in range(len(배선들))] + [
        "within_document_owner_rotation", "source_token_count", "source_unique_count", "source_base_frequency"
    ]
    합집합동점 = 0
    for 번호 in 유효질의:
        질의 = 특징들[번호]
        화자들 = list(질의["speakers"])
        정답 = 정답표지들[번호]
        정답자리 = 화자들.index(정답)
        주력점수 = 주력누적[번호] / int(지지표적수[번호])
        대조점수들 = [대조누적[k][번호] / int(지지표적수[번호]) for k in range(len(배선들))]
        순환순서 = sorted(
            range(len(화자들)),
            key=lambda 자리: (
                질의["source_token_counts"][화자들[자리]],
                질의["source_utterance_counts"][화자들[자리]],
                화자들[자리],
            ),
        )
        소유순환 = np.empty(len(화자들), dtype=np.float64)
        for 앞, 뒤 in zip(순환순서, 순환순서[1:] + 순환순서[:1]):
            소유순환[앞] = 주력점수[뒤]
        토큰점수 = np.asarray([질의["source_token_counts"][화자] for 화자 in 화자들], dtype=np.float64)
        고유점수 = np.asarray([len(질의["source_ids"][화자]) for 화자 in 화자들], dtype=np.float64)
        빈도점수 = np.asarray([
            float(np.mean(np.log1p(빈도[질의["source_ids"][화자]]))) if len(질의["source_ids"][화자]) else 0.0
            for 화자 in 화자들
        ])
        대조점수들.extend([소유순환, 토큰점수, 고유점수, 빈도점수])
        합집합점수 = float(np.mean(주력점수))
        합집합동점 += int(len(set([합집합점수] * len(화자들))) == 1)
        팔행[질의["arm"]].append({
            "doc_id": 질의["doc_id"],
            "main_active": 유일승자(주력점수) >= 0,
            "main_correct": 유일승자(주력점수) == 정답자리,
            "controls_correct": [유일승자(점수) == 정답자리 for 점수 in 대조점수들],
        })

    팔결과 = {}
    개발관문 = {}
    for 팔 in ("SC1", "SC2"):
        행들 = 팔행[팔]
        주력전체 = float(np.mean([행["main_correct"] for 행 in 행들]))
        활성행 = [행 for 행 in 행들 if 행["main_active"]]
        주력활성 = float(np.mean([행["main_correct"] for 행 in 활성행])) if 활성행 else 0.0
        대조전체 = [float(np.mean([행["controls_correct"][k] for 행 in 행들])) for k in range(len(대조이름))]
        대조활성 = [float(np.mean([행["controls_correct"][k] for 행 in 활성행])) if 활성행 else 0.0 for k in range(len(대조이름))]
        최강자리 = int(np.argmax(np.asarray(d대조 := 대조전체)))
        최강이름 = 대조이름[최강자리]
        문서별차이: dict[str, list[float]] = collections.defaultdict(list)
        for 행 in 행들:
            문서별차이[행["doc_id"]].append(float(행["main_correct"]) - float(행["controls_correct"][최강자리]))
        하한 = 문서묶음하한(문서별차이, 붓스트랩횟수, 붓스트랩씨앗 + (0 if 팔 == "SC1" else 1))
        팔결과[팔] = {
            "queries": len(행들),
            "activated_queries": len(활성행),
            "main_accuracy_all": 주력전체,
            "main_accuracy_activated": 주력활성,
            "controls": {
                이름: {"accuracy_all": 대조전체[k], "accuracy_on_main_activated": 대조활성[k]}
                for k, 이름 in enumerate(대조이름)
            },
            "strongest_control": 최강이름,
            "main_minus_strongest_all": 주력전체 - 대조전체[최강자리],
            "main_minus_strongest_on_activated": 주력활성 - 대조활성[최강자리],
            "document_bootstrap_95_lower": 하한,
        }
        개발관문[f"{팔}_G1_main_minus_strongest_activated_ge_020"] = 주력활성 - 대조활성[최강자리] >= 0.20
        개발관문[f"{팔}_G2_main_minus_strongest_all_ge_020"] = 주력전체 - 대조전체[최강자리] >= 0.20
        개발관문[f"{팔}_G3_document_bootstrap_lower_gt_0"] = 하한 > 0.0
    개발관문["G4_union_control_all_ties"] = 합집합동점 == len(유효질의)
    개발실패 = [이름 for 이름, 통과 in 개발관문.items() if not 통과]
    기본결과["performance"] = 팔결과
    기본결과["union_control_ties"] = 합집합동점
    기본결과["development_gates"] = 개발관문
    기본결과["development_failed_gates"] = 개발실패
    기본결과["verdict"] = (
        "GLIM3_376Q_STRICT_UNSEEN_SPEAKER_OWNERSHIP_TRANSFER_PASS"
        if not 개발실패
        else "GLIM3_376Q_STRICT_UNSEEN_SPEAKER_OWNERSHIP_TRANSFER_FAIL"
    )
    기본결과["claim_boundary"] = (
        "열린 510문서 개발판의 동결 CCTC 화자귀속 전이만 판정한다. 의미학습·독립승격·"
        "후보없는 전체어휘 출력·완성도 향상은 판정하지 않는다."
    )
    기본결과["elapsed_seconds"] = time.perf_counter() - 시작
    기본결과["peak_rss_proxy_bytes"] = 현재메모리()
    return 기본결과


def 인수() -> argparse.Namespace:
    파서 = argparse.ArgumentParser()
    파서.add_argument("--smoke", action="store_true")
    파서.add_argument("--deadline-seconds", type=float, default=600.0)
    파서.add_argument("--output-dir", type=Path, default=결과경로)
    return 파서.parse_args()


def main() -> None:
    args = 인수()
    결과 = 실행(args)
    이름 = "glim3_376q_actual_type_smoke.json" if args.smoke else "glim3_376q_strict_unseen_speaker_ownership.json"
    경로 = args.output_dir / 이름
    원자JSON(결과, 경로)
    진행("VERDICT", verdict=결과["verdict"], elapsed=round(float(결과.get("elapsed_seconds", 결과.get("elapsed_seconds_before_labels", 0.0))), 3))
    진행("RESULTS", path=str(경로))


if __name__ == "__main__":
    main()
