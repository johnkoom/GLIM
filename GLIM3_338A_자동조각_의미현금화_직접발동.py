#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 338A — 자동조각 의미현금화 직접발동.

338P의 경계 규칙을 고정해 자동조각·맞춤 경계뒤섞기·한음절·사람어절을 같은
334P CCTC와 같은 열린 337P 전체어휘 시험대에서 비교한다. 이 파일의 성능 모드는
발견정찰이며 독립 승격 주장을 하지 않는다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy import sparse


코드버전 = "GLIM3_338A_AUTOMATIC_CHUNK_SEMANTIC_CASHIN_SCOUT_V1"
기본작업공간 = Path(__file__).resolve().parent
기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기본카드 = 기본작업공간 / "GLIM3_338A_자동조각_의미현금화_직접발동카드.md"
기본출력 = 기본작업공간 / "_glim3_338a_local"
기본337P공개 = 기본작업공간 / "_glim3_337p_contract"
기본337P봉인 = 기본작업공간 / "_glim3_337p_sealed"

큰바이트 = 20_000_000
어휘폭 = 30_000
공통우주하한 = 20_000
다리진입상한 = 3_000
내부시한초 = 600.0
붓스트랩횟수 = 2_000
붓스트랩씨앗 = 338_801

기대해시 = {
    "338P_code": "f307b76a08864f58c352a10cd2ad5ee675906e94f6da01bfee270306349783fa",
    "338P_card": "cdb5dba63a4596f7c845dc7ef86216920dcb7de4f0cfc097d5f480d199ea27b0",
    "338P_result": "4b49ae801d91b9675e804f73e746017176caae286579ddbE746576328a4a860a".lower(),
    "337P_code": "3b3920d3d102cd902a662ac7652bca87738ca92f4a6adb0a2d964195f76962f3",
    "337P_card": "03afe783c30f755a26cc09479567b7c3b3abac762ec214e6af747a25f762e0bd",
    "337P_query": "50ef00d6708d4cf5a1ff87377eb3542fef060c8e7a6a0a4878760c7477f0ad88",
    "337P_labels": "ca8682a5266571faf8fdd225d154452b4b8e62b481f2eef98b0112651e4e3834",
}


class 실험오류(RuntimeError):
    pass


class 점수금지(실험오류):
    pass


class 예산미달(실험오류):
    pass


def 진행(표지: str, **값: Any) -> None:
    꼬리 = " ".join(f"{열쇠}={값[열쇠]}" for 열쇠 in sorted(값))
    print(f"[{표지}] {꼬리}", flush=True)


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 조각 in iter(lambda: 손잡이.read(1 << 20), b""):
            해시.update(조각)
    return 해시.hexdigest()


def JSON읽기(경로: Path) -> Any:
    with 경로.open("r", encoding="utf-8") as 손잡이:
        return json.load(손잡이)


def 원자JSON쓰기(경로: Path, 내용: Any) -> str:
    경로.parent.mkdir(parents=True, exist_ok=True)
    원시 = (json.dumps(내용, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    임시 = 경로.with_name(경로.name + f".tmp.{os.getpid()}")
    try:
        with 임시.open("wb") as 손잡이:
            손잡이.write(원시)
            손잡이.flush()
            os.fsync(손잡이.fileno())
        os.replace(임시, 경로)
    finally:
        if 임시.exists():
            임시.unlink()
    return hashlib.sha256(원시).hexdigest()


def 모듈읽기(경로: Path, 이름: str):
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    if 명세 is None or 명세.loader is None:
        raise 실험오류(f"모듈 적재 실패: {경로}")
    모듈 = importlib.util.module_from_spec(명세)
    sys.modules[이름] = 모듈
    명세.loader.exec_module(모듈)
    return 모듈


class 시계:
    def __init__(self, 한도초: float = 내부시한초):
        self.시작 = time.perf_counter()
        self.한도초 = 한도초

    def 경과(self) -> float:
        return time.perf_counter() - self.시작

    def 확인(self, 단계: str = "", **_정보: Any) -> None:
        if self.경과() > self.한도초:
            raise 예산미달(f"{단계}: {self.경과():.3f}초가 {self.한도초:.1f}초를 넘음")


def 최고RSS() -> int | None:
    try:
        import psutil  # type: ignore

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return None


def 경로들(args: argparse.Namespace) -> dict[str, Path]:
    작업공간 = Path(args.workspace).resolve()
    공개 = Path(args.public_337p_dir).resolve()
    봉인 = Path(args.sealed_337p_dir).resolve()
    출력 = Path(args.output_dir).resolve()
    return {
        "workspace": 작업공간,
        "code": Path(__file__).resolve(),
        "card": Path(args.card).resolve(),
        "corpus": Path(args.corpus).resolve(),
        "338P_code": 작업공간 / "GLIM3_338P_연결발생_가변글몸조각_독립재현.py",
        "338P_card": 작업공간 / "GLIM3_338P_연결발생_가변글몸조각_독립재현카드.md",
        "338P_result": 작업공간 / "_glim3_338p_local" / "glim3_338p_independent_results.json",
        "337P_code": 작업공간 / "GLIM3_337P_두닻문맥합류_새자연표본재현.py",
        "337P_card": 작업공간 / "GLIM3_337P_두닻문맥합류_새자연표본재현카드.md",
        "337P_query": 공개 / "glim3_337p_unlabeled_queries.json",
        "337P_labels": 봉인 / "glim3_337p_labels.json",
        "smoke": 출력 / "glim3_338a_pipeline_smoke.json",
        "results": 출력 / "glim3_338a_activation_scout_results.json",
    }


def 동결검증(경로: dict[str, Path]) -> dict[str, Any]:
    for 이름 in (
        "code", "card", "corpus", "338P_code", "338P_card", "338P_result",
        "337P_code", "337P_card", "337P_query", "337P_labels",
    ):
        if not 경로[이름].is_file():
            raise FileNotFoundError(경로[이름])
    for 이름 in 기대해시:
        실제 = 파일해시(경로[이름])
        if 실제 != 기대해시[이름]:
            raise 실험오류(f"{이름} SHA-256 불일치: {실제}")
    결과338 = JSON읽기(경로["338P_result"])
    if 결과338.get("verdict") != "GLIM3_338P_EMERGENT_VARIABLE_FRAME_CHUNKS_PASS":
        raise 실험오류("338P PASS 결과가 아님")
    if not all(bool(값) for 값 in 결과338.get("gates", {}).values()):
        raise 실험오류("338P 세부관문 가운데 실패가 있음")
    return {
        "338p_verdict": 결과338["verdict"],
        "338p_main_auc": 결과338["primary"]["main_auc"],
        "338p_chunk_f1": 결과338["local_peak_chunks"]["f1"],
    }


class 준비인수:
    pass


def 상태337준비(args: argparse.Namespace, 경로: dict[str, Path], 시간: 시계):
    m337 = 모듈읽기(경로["337P_code"], "glim3_337p_frozen_for_338a")
    값 = 준비인수()
    값.workspace = str(경로["workspace"])
    값.corpus = str(경로["corpus"])
    값.public_output_dir = str(Path(args.public_337p_dir).resolve())
    값.sealed_output_dir = str(Path(args.sealed_337p_dir).resolve())
    상태 = m337.자산준비(값, 시간)
    행들, 계약감사 = m337.공개계약검증(상태)
    if len(행들) != 164:
        raise 실험오류("337P 공개질의 164행 재생 실패")
    return m337, 상태, 행들, 계약감사


def 학습글몸문서들(
    말뭉치: Path,
    m334,
    전수표: tuple[int, ...],
    시간: 시계,
) -> Iterable[tuple[int, ...]]:
    본문서: set[bytes] = set()
    읽은바이트 = 0
    원시행 = 0
    with 말뭉치.open("rb") as 손잡이:
        while 읽은바이트 < 큰바이트:
            시작 = 읽은바이트
            원시 = 손잡이.readline()
            if not 원시:
                break
            끝 = 시작 + len(원시)
            if 끝 > 큰바이트:
                break
            읽은바이트 = 끝
            원시행 += 1
            해석 = m334.한글낱말들과위치(원시)
            if 해석 is None:
                continue
            낱말들, _위치 = 해석
            문서해시 = m334.정규해시(낱말들)
            if 문서해시 in 본문서:
                continue
            본문서.add(문서해시)
            if m334.시험접기(문서해시):
                continue
            글몸들 = tuple(
                전수표[ord(글자) - 0xAC00]
                for 낱말 in 낱말들
                for 글자 in 낱말
            )
            if len(글몸들) >= 2:
                yield 글몸들
            if 원시행 % 10_000 == 0:
                시간.확인("training_document_scan", raw_lines=원시행)


def 엔트로피학습(
    말뭉치: Path,
    m334,
    m338,
    전수표: tuple[int, ...],
    시간: 시계,
) -> tuple[dict[int, int], dict[int, int], dict[int, int], dict[str, int]]:
    전이: dict[int, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    문서수 = 음절수 = 전이수 = 0
    for 글몸들 in 학습글몸문서들(말뭉치, m334, 전수표, 시간):
        문서수 += 1
        음절수 += len(글몸들)
        for 현재, 다음글몸 in zip(글몸들, 글몸들[1:]):
            전이[현재][다음글몸] += 1
            전이수 += 1
    엔트로피, 지지도 = m338.엔트로피표(dict(전이))
    뒤섞기, 이동가능, 감사 = m338.맞춤뒤섞기(엔트로피, 지지도)
    if len(이동가능) / max(1, len(지지도)) < 0.90:
        raise 점수금지("엔트로피 대조배선의 이동가능 글몸 비율이 90% 미만")
    return 엔트로피, 뒤섞기, 지지도, {
        "documents": 문서수,
        "syllables": 음절수,
        "transitions": 전이수,
        "source_frames": len(지지도),
        **감사,
    }


def 가변조각(글몸들: tuple[int, ...], 점수표: dict[int, int]) -> tuple[tuple[int, ...], ...]:
    if not 글몸들:
        return ()
    if len(글몸들) == 1:
        return (글몸들,)
    점수 = [점수표.get(글몸, -256) for 글몸 in 글몸들[:-1]]
    경계 = [
        번호 + 1
        for 번호 in range(1, len(점수) - 1)
        if 점수[번호] > 점수[번호 - 1] and 점수[번호] >= 점수[번호 + 1]
    ]
    결과: list[tuple[int, ...]] = []
    앞 = 0
    for 끝 in 경계:
        결과.append(글몸들[앞:끝])
        앞 = 끝
    결과.append(글몸들[앞:])
    return tuple(결과)


def 음절조각(글몸들: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    return tuple((글몸,) for 글몸 in 글몸들)


def 정수Q8로그비(분자: int, 분모: int) -> int:
    """322A/334P와 같은 무실수 Q8 log2(분자/분모) 근사."""
    if 분자 <= 분모 or 분모 <= 0:
        return 0
    값 = (분자 << 31) // 분모
    지수 = 값.bit_length() - 32
    값 >>= 지수
    소수 = 0
    for 번호 in range(8):
        값 = (값 * 값) >> 31
        if 값 >= 1 << 32:
            값 >>= 1
            소수 |= 1 << (7 - 번호)
    return 지수 * 256 + 소수


class 장작성기:
    def __init__(self, 이름: str):
        self.이름 = 이름
        self.단위빈도: collections.Counter[tuple[int, ...]] = collections.Counter()
        self.쌍빈도: collections.Counter[tuple[tuple[int, ...], tuple[int, ...]]] = collections.Counter()
        self.문서수 = 0
        self.단위수 = 0

    def 더하기(self, 단위들: tuple[tuple[int, ...], ...]) -> None:
        if not 단위들:
            return
        self.문서수 += 1
        self.단위수 += len(단위들)
        self.단위빈도.update(단위들)
        self.쌍빈도.update(zip(단위들, 단위들[1:]))

    def 완성(self) -> dict[str, Any]:
        단위들 = sorted(self.단위빈도, key=lambda 단위: (-self.단위빈도[단위], 단위))
        번호 = {단위: i for i, 단위 in enumerate(단위들)}
        크기 = len(단위들)
        행합 = np.zeros(크기, dtype=np.int64)
        열합 = np.zeros(크기, dtype=np.int64)
        전체 = int(sum(self.쌍빈도.values()))
        for (왼단위, 오른단위), 횟수 in self.쌍빈도.items():
            행합[번호[왼단위]] += int(횟수)
            열합[번호[오른단위]] += int(횟수)
        행: list[int] = []
        열: list[int] = []
        값: list[int] = []
        for (왼단위, 오른단위), 횟수 in self.쌍빈도.items():
            i, j = 번호[왼단위], 번호[오른단위]
            분자 = int(횟수) * 전체
            분모 = int(행합[i]) * int(열합[j])
            if 분자 <= 분모 or 분모 <= 0:
                continue
            Q8 = 정수Q8로그비(분자, 분모)
            if Q8 > 0:
                행.append(i)
                열.append(j)
                값.append(Q8)
        csr = sparse.coo_matrix(
            (np.asarray(값, dtype=np.int64), (np.asarray(행), np.asarray(열))),
            shape=(크기, 크기), dtype=np.int64,
        ).tocsr()
        csr.sum_duplicates()
        csr.sort_indices()
        csc = csr.tocsc()
        csc.sort_indices()
        if np.any(csr.data <= 0) or csr.has_canonical_format is False:
            raise 실험오류(f"{self.이름} 양수 Q8 CSR 계약 실패")
        진입차수 = np.diff(csc.indptr).astype(np.int64)
        적격 = (진입차수 > 0) & (진입차수 <= 다리진입상한)
        길이 = np.asarray([len(단위) for 단위 in 단위들], dtype=np.int64)
        최대값 = int(csr.data.max()) if csr.nnz else 0
        최대열합 = int(np.asarray(csc.sum(axis=0)).reshape(-1).max()) if csr.nnz else 0
        return {
            "name": self.이름,
            "units": 단위들,
            "unit_to_id": 번호,
            "csr": csr,
            "csc": csc,
            "eligible": 적격,
            "max_value": 최대값,
            "max_column_sum": 최대열합,
            "audit": {
                "documents": self.문서수,
                "unit_occurrences": self.단위수,
                "unique_units": 크기,
                "raw_positive_pairs": len(self.쌍빈도),
                "q8_positive_edges": int(csr.nnz),
                "eligible_bridges": int(np.count_nonzero(적격)),
                "unit_length_mean_unweighted": float(np.mean(길이)) if len(길이) else 0.0,
                "unit_length_max": int(np.max(길이)) if len(길이) else 0,
            },
        }


def 세장만들기(
    말뭉치: Path,
    m334,
    전수표: tuple[int, ...],
    자동점수: dict[int, int],
    뒤섞기점수: dict[int, int],
    시간: 시계,
) -> dict[str, dict[str, Any]]:
    작성기 = {
        "자동조각": 장작성기("자동조각"),
        "경계뒤섞기": 장작성기("경계뒤섞기"),
        "한음절": 장작성기("한음절"),
    }
    for 문서번호, 글몸들 in enumerate(학습글몸문서들(말뭉치, m334, 전수표, 시간)):
        작성기["자동조각"].더하기(가변조각(글몸들, 자동점수))
        작성기["경계뒤섞기"].더하기(가변조각(글몸들, 뒤섞기점수))
        작성기["한음절"].더하기(음절조각(글몸들))
        if 문서번호 % 5_000 == 0:
            시간.확인("unit_graph_count", documents=문서번호)
    결과 = {이름: 빌더.완성() for 이름, 빌더 in 작성기.items()}
    시간.확인("unit_graph_compile")
    return 결과


def 낱말글몸(낱말: str, 전수표: tuple[int, ...]) -> tuple[int, ...]:
    글몸들 = tuple(전수표[ord(글자) - 0xAC00] for 글자 in 낱말 if "가" <= 글자 <= "힣")
    if len(글몸들) != len(낱말):
        raise 실험오류(f"고정어휘에 비한글이 섞임: {낱말!r}")
    return 글몸들


def 최소관측분해(
    원형: tuple[int, ...],
    단위번호: dict[tuple[int, ...], int],
) -> tuple[int, ...] | None:
    """원형을 관측조각으로 완전히 덮되 조각 수 최소, 왼쪽 긴 조각 우선."""
    길이 = len(원형)
    최선: list[tuple[tuple[int, ...], tuple[int, ...]] | None] = [None] * (길이 + 1)
    최선[길이] = ((), ())
    for 시작 in range(길이 - 1, -1, -1):
        후보들: list[tuple[tuple[Any, ...], tuple[int, ...], tuple[int, ...]]] = []
        for 끝 in range(시작 + 1, 길이 + 1):
            단위 = 원형[시작:끝]
            번호 = 단위번호.get(단위)
            뒤 = 최선[끝]
            if 번호 is None or 뒤 is None:
                continue
            번호열 = (int(번호),) + 뒤[0]
            길이열 = (끝 - 시작,) + 뒤[1]
            열쇠 = (len(번호열), tuple(-값 for 값 in 길이열), 번호열)
            후보들.append((열쇠, 번호열, 길이열))
        if 후보들:
            _열쇠, 번호열, 길이열 = min(후보들, key=lambda 항: 항[0])
            최선[시작] = (번호열, 길이열)
    return None if 최선[0] is None else 최선[0][0]


def 낱말사상(
    낱말들: list[str],
    전수표: tuple[int, ...],
    장: dict[str, Any],
    점수표: dict[int, int] | None,
) -> dict[str, Any]:
    단위번호 = 장["unit_to_id"]
    사상: list[tuple[int, ...]] = []
    유효 = np.zeros(len(낱말들), dtype=np.bool_)
    행: list[int] = []
    열: list[int] = []
    값: list[int] = []
    길이 = np.zeros(len(낱말들), dtype=np.int64)
    정확낱말 = 0
    분해낱말 = 0
    for 낱말번호, 낱말 in enumerate(낱말들):
        글몸들 = 낱말글몸(낱말, 전수표)
        단위들 = 음절조각(글몸들) if 점수표 is None else 가변조각(글몸들, 점수표)
        번호목록: list[int] = []
        분해사용 = False
        실패 = False
        for 단위 in 단위들:
            번호 = 단위번호.get(단위)
            if 번호 is not None:
                번호목록.append(int(번호))
                continue
            하위 = 최소관측분해(단위, 단위번호)
            if 하위 is None:
                실패 = True
                break
            번호목록.extend(하위)
            분해사용 = True
        번호들 = (-1,) if 실패 else tuple(번호목록)
        사상.append(번호들)
        길이[낱말번호] = len(번호들)
        if 번호들 and min(번호들) >= 0:
            유효[낱말번호] = True
            if 분해사용:
                분해낱말 += 1
            else:
                정확낱말 += 1
            수 = collections.Counter(번호들)
            for 단위, 횟수 in 수.items():
                행.append(int(단위))
                열.append(낱말번호)
                값.append(int(횟수))
    발생 = sparse.coo_matrix(
        (np.asarray(값, dtype=np.int64), (np.asarray(행), np.asarray(열))),
        shape=(len(장["units"]), len(낱말들)), dtype=np.int64,
    ).tocsr()
    발생.sum_duplicates()
    발생.sort_indices()
    return {
        "mapping": 사상,
        "valid": 유효,
        "length": 길이,
        "incidence": 발생,
        "audit": {
            "valid_words": int(np.count_nonzero(유효)),
            "coverage": float(np.mean(유효)),
            "exact_observed_words": 정확낱말,
            "lossless_backoff_words": 분해낱말,
            "invalid_words": int(len(낱말들) - np.count_nonzero(유효)),
            "incidence_nnz": int(발생.nnz),
            "mean_units_per_valid_word": float(np.mean(길이[유효])) if np.any(유효) else 0.0,
        },
    }


def 단위전체점수(장: dict[str, Any], 출발: int) -> tuple[np.ndarray, int]:
    csr, csc = 장["csr"], 장["csc"]
    왼쪽, 오른쪽 = csr.indptr[출발], csr.indptr[출발 + 1]
    다리 = csr.indices[왼쪽:오른쪽]
    출발값 = csr.data[왼쪽:오른쪽]
    유지 = 장["eligible"][다리]
    다리 = 다리[유지]
    출발값 = 출발값[유지]
    상태 = np.zeros(csr.shape[0], dtype=np.int64)
    행합 = 0
    for 가운데, 값 in zip(다리, 출발값):
        왼쪽2, 오른쪽2 = csc.indptr[가운데], csc.indptr[가운데 + 1]
        np.add.at(상태, csc.indices[왼쪽2:오른쪽2], int(값) * csc.data[왼쪽2:오른쪽2])
        행합 += int(값)
    상태[출발] = 0
    상계 = 행합 * int(장["max_value"]) * int(장["max_column_sum"])
    if 상계 >= 1 << 63:
        raise 점수금지(f"{장['name']} int64 CCTC 상계 초과")
    점수 = np.asarray(csr.T.dot(상태), dtype=np.int64).reshape(-1)
    if np.any(점수 < 0):
        raise 실험오류(f"{장['name']} CCTC 음수 발생")
    return 점수, 상계


def 느린단위전체점수(장: dict[str, Any], 출발: int) -> np.ndarray:
    csr, csc = 장["csr"], 장["csc"]
    상태 = np.zeros(csr.shape[0], dtype=np.int64)
    for 자리 in range(csr.indptr[출발], csr.indptr[출발 + 1]):
        다리 = int(csr.indices[자리])
        if not bool(장["eligible"][다리]):
            continue
        출발값 = int(csr.data[자리])
        for 자리2 in range(csc.indptr[다리], csc.indptr[다리 + 1]):
            대여자 = int(csc.indices[자리2])
            상태[대여자] += 출발값 * int(csc.data[자리2])
    상태[출발] = 0
    결과 = np.zeros(csr.shape[0], dtype=np.int64)
    for 도착 in range(csr.shape[0]):
        합 = 0
        for 자리 in range(csc.indptr[도착], csc.indptr[도착 + 1]):
            대여자 = int(csc.indices[자리])
            합 += int(상태[대여자]) * int(csc.data[자리])
        결과[도착] = 합
    return 결과


def 낱말전체점수(
    장: dict[str, Any],
    사상: dict[str, Any],
    출발낱말: int,
    느린검증: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    출발단위 = 사상["mapping"][출발낱말]
    if not 출발단위 or min(출발단위) < 0:
        raise 점수금지(f"{장['name']} 출발낱말 사상 무효")
    합 = np.zeros(장["csr"].shape[0], dtype=np.int64)
    상계합 = 0
    for 단위 in 출발단위:
        점수, 상계 = 단위전체점수(장, int(단위))
        if 상계합 + 상계 >= 1 << 63:
            raise 점수금지(f"{장['name']} 다중출발 int64 상계 초과")
        합 += 점수
        상계합 += 상계
        if 느린검증:
            느림 = 느린단위전체점수(장, int(단위))
            if not np.array_equal(점수, 느림):
                raise 실험오류(f"{장['name']} 느린 정수참조 불일치")
    분자 = np.asarray(사상["incidence"].T.dot(합), dtype=np.int64).reshape(-1)
    분모 = np.maximum(1, np.asarray(사상["length"], dtype=np.int64))
    if 분자.size != 어휘폭 or np.any(분자 < 0):
        raise 실험오류(f"{장['name']} 낱말점수 자료계약 위반")
    if int(np.max(분자)) * int(np.max(분모)) >= 1 << 63:
        raise 점수금지(f"{장['name']} 유리수 교차곱 상계 초과")
    if 느린검증:
        명시 = np.asarray(
            [sum(int(합[단위]) for 단위 in 번호들 if 단위 >= 0) for 번호들 in 사상["mapping"]],
            dtype=np.int64,
        )
        if not np.array_equal(분자, 명시):
            raise 실험오류(f"{장['name']} 낱말 발생행렬 정수참조 불일치")
    return 분자, 분모, {"source_units": len(출발단위), "upper_bound": 상계합}


def 조각자산준비(args: argparse.Namespace, 시간: 시계) -> dict[str, Any]:
    경로 = 경로들(args)
    동결감사 = 동결검증(경로)
    m338 = 모듈읽기(경로["338P_code"], "glim3_338p_frozen_for_338a")
    m337, 상태337, 행들, 계약감사 = 상태337준비(args, 경로, 시간)
    전수표, 글몸감사 = m338.글몸전수표()
    자동점수, 뒤섞기점수, _지지도, 엔트로피감사 = 엔트로피학습(
        경로["corpus"], 상태337["m334"], m338, 전수표, 시간
    )
    장들 = 세장만들기(
        경로["corpus"], 상태337["m334"], 전수표, 자동점수, 뒤섞기점수, 시간
    )
    사상 = {
        "자동조각": 낱말사상(상태337["words"], 전수표, 장들["자동조각"], 자동점수),
        "경계뒤섞기": 낱말사상(상태337["words"], 전수표, 장들["경계뒤섞기"], 뒤섞기점수),
        "한음절": 낱말사상(상태337["words"], 전수표, 장들["한음절"], None),
    }
    공통유효 = 사상["자동조각"]["valid"] & 사상["경계뒤섞기"]["valid"] & 사상["한음절"]["valid"]
    공통덮임 = float(np.mean(공통유효))
    if 공통덮임 < 0.80:
        raise 점수금지(f"자동·뒤섞기·음절 공통 유효어휘 덮임 {공통덮임:.6f} < 0.80")
    시간.확인("chunk_assets")
    return {
        "paths": 경로,
        "frozen_audit": 동결감사,
        "m337": m337,
        "state337": 상태337,
        "rows": 행들,
        "contract_audit": 계약감사,
        "frames": 전수표,
        "frame_audit": 글몸감사,
        "entropy_audit": 엔트로피감사,
        "graphs": 장들,
        "mappings": 사상,
        "common_valid": 공통유효,
        "common_valid_coverage": 공통덮임,
    }


def 무표지점수준비(자산: dict[str, Any], 질의수: int, 시간: 시계) -> dict[str, Any]:
    행들 = 자산["rows"][:질의수]
    상태 = 자산["state337"]
    m337 = 자산["m337"]
    캐시: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    정수감사 = collections.Counter()
    발동 = collections.Counter()
    서명차이 = 0
    우주들: list[np.ndarray] = []
    점수행: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
    최소우주 = 어휘폭
    for 순번, 행 in enumerate(행들):
        출발 = int(행["a2"])
        우주 = m337.우주만들기(상태, 행) & 자산["common_valid"]
        우주크기 = int(np.count_nonzero(우주))
        최소우주 = min(최소우주, 우주크기)
        if 우주크기 < 공통우주하한:
            raise 점수금지(f"질의 {순번} 공통 유효우주 {우주크기} < {공통우주하한}")
        팔점수: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for 팔 in ("자동조각", "경계뒤섞기", "한음절"):
            열쇠 = (팔, 출발)
            if 열쇠 not in 캐시:
                분자, 분모, _감사 = 낱말전체점수(
                    자산["graphs"][팔], 자산["mappings"][팔], 출발, 느린검증=순번 < 4
                )
                캐시[열쇠] = (분자, 분모)
                if 순번 < 4:
                    정수감사[팔] += 1
            팔점수[팔] = 캐시[열쇠]
            if np.any(팔점수[팔][0][우주] > 0):
                발동[팔] += 1
        사람점수, _비용 = 상태["m334"].전체점수(상태["graph20"], 출발)
        팔점수["사람어절"] = (사람점수, np.ones(어휘폭, dtype=np.int64))
        if np.any(사람점수[우주] > 0):
            발동["사람어절"] += 1
        자분, 자모 = 팔점수["자동조각"]
        뒤분, 뒤모 = 팔점수["경계뒤섞기"]
        if np.any(자분[우주] * 뒤모[우주] != 뒤분[우주] * 자모[우주]):
            서명차이 += 1
        우주들.append(우주)
        점수행.append(팔점수)
        시간.확인("label_free_scores", query=순번 + 1, queries=len(행들))
    발동률 = {팔: 발동[팔] / len(행들) for 팔 in ("자동조각", "경계뒤섞기", "한음절", "사람어절")}
    직접관문 = {
        "common_valid_vocab_coverage_ge_080": 자산["common_valid_coverage"] >= 0.80,
        "all_common_universes_ge_20000": 최소우주 >= 공통우주하한,
        "all_three_unit_arms_activation_ge_080": all(발동률[팔] >= 0.80 for 팔 in ("자동조각", "경계뒤섞기", "한음절")),
        "auto_deranged_signature_difference_ge_095": 서명차이 / len(행들) >= 0.95,
        "first4_slow_integer_reference_exact": all(정수감사[팔] >= min(4, len(행들)) for 팔 in ("자동조각", "경계뒤섞기", "한음절")),
    }
    if not all(직접관문.values()):
        raise 점수금지(f"무표지 직접발동 관문 실패: {직접관문}")
    return {
        "rows": 행들,
        "universes": 우주들,
        "scores": 점수행,
        "activation_rates": 발동률,
        "signature_difference_rate": 서명차이 / len(행들),
        "minimum_common_universe": 최소우주,
        "integer_reference_counts": dict(정수감사),
        "gates": 직접관문,
    }


def 성능개봉(자산: dict[str, Any], 무표지: dict[str, Any], 붓스트랩수: int, 시간: 시계) -> dict[str, Any]:
    표지자료 = JSON읽기(자산["paths"]["337P_labels"])
    표적들 = {int(열쇠): int(값) for 열쇠, 값 in 표지자료.get("answers", {}).items()}
    if len(표적들) != 164:
        raise 실험오류("337P 표지 164개 계약 불일치")
    팔들 = ("자동조각", "경계뒤섞기", "한음절", "사람어절")
    AUC들 = {팔: [] for 팔 in 팔들}
    길이짧은 = []
    길이긴 = []
    정답발동 = {팔: 0 for 팔 in 팔들}
    낱말길이 = np.asarray([len(낱말) for 낱말 in 자산["state337"]["words"]], dtype=np.int64)
    for 번호, (행, 우주, 팔점수) in enumerate(zip(무표지["rows"], 무표지["universes"], 무표지["scores"])):
        표적 = 표적들[int(행["contract_id"])]
        if not bool(우주[표적]):
            raise 점수금지(f"질의 {번호} 정답이 공통 유효우주 밖")
        for 팔 in 팔들:
            지표 = 자산["state337"]["m334"].한질의지표(팔점수[팔], 표적, 우주)
            AUC들[팔].append(float(지표["auc"]))
            정답발동[팔] += int(지표["target_positive"])
        길이긴.append(float(자산["state337"]["m334"].한질의지표(낱말길이, 표적, 우주)["auc"]))
        길이짧은.append(float(자산["state337"]["m334"].한질의지표(-낱말길이, 표적, 우주)["auc"]))
    성분 = 자산["m337"].성분번호들(무표지["rows"], 표적들)
    비교 = {}
    for 대조, 씨앗 in (("경계뒤섞기", 338_811), ("한음절", 338_812), ("사람어절", 338_813)):
        구간 = 자산["state337"]["m334"].끝점성분붓스트랩(
            AUC들["자동조각"], AUC들[대조], 성분, 씨앗, 붓스트랩수, 시간.확인
        )
        비교[대조] = {
            "mean_delta": float(np.mean(np.asarray(AUC들["자동조각"]) - np.asarray(AUC들[대조]))),
            "component_bootstrap_95": 구간,
        }
    평균AUC = {팔: float(np.mean(AUC들[팔])) for 팔 in 팔들}
    길이AUC = max(float(np.mean(길이짧은)), float(np.mean(길이긴)))
    발동률 = {팔: 정답발동[팔] / len(무표지["rows"]) for 팔 in 팔들}
    관문 = {
        "G1_auto_auc_ge_070": 평균AUC["자동조각"] >= 0.70,
        "G2_auto_minus_deranged_ge_005_ci_lower_gt_0": 비교["경계뒤섞기"]["mean_delta"] >= 0.05
        and 비교["경계뒤섞기"]["component_bootstrap_95"][0] > 0,
        "G3_auto_minus_syllable_ge_003_ci_lower_gt_0": 비교["한음절"]["mean_delta"] >= 0.03
        and 비교["한음절"]["component_bootstrap_95"][0] > 0,
        "G4_auto_within_008_of_human_words": 평균AUC["자동조각"] >= 평균AUC["사람어절"] - 0.08,
        "G5_auto_minus_candidate_length_ge_005": 평균AUC["자동조각"] - 길이AUC >= 0.05,
        "G6_auto_target_activation_ge_080": 발동률["자동조각"] >= 0.80,
    }
    판정 = "GLIM3_338A_AUTOMATIC_CHUNK_SEMANTIC_CASHIN_GO" if all(관문.values()) else "GLIM3_338A_AUTOMATIC_CHUNK_SEMANTIC_CASHIN_FAIL"
    return {
        "verdict": 판정,
        "gates": 관문,
        "queries": len(무표지["rows"]),
        "auc": 평균AUC,
        "target_activation_rates": 발동률,
        "comparisons": 비교,
        "candidate_length_controls": {
            "shorter_first_auc": float(np.mean(길이짧은)),
            "longer_first_auc": float(np.mean(길이긴)),
            "strongest_auc": 길이AUC,
            "auto_minus_strongest": 평균AUC["자동조각"] - 길이AUC,
        },
    }


def 자기시험() -> dict[str, Any]:
    가짜 = (11, 22, 33, 44, 55, 66)
    점수 = {11: 0, 22: 10, 33: 3, 44: 9, 55: 1}
    조각 = 가변조각(가짜, 점수)
    if tuple(x for 부분 in 조각 for x in 부분) != 가짜 or len(조각) < 2:
        raise 실험오류("가변조각 왕복 자기시험 실패")
    작성 = 장작성기("자기시험")
    작성.더하기(((1,), (2,), (1,), (3,)))
    작성.더하기(((1,), (2,), (4,)))
    장 = 작성.완성()
    if 장["csr"].dtype != np.int64 or 장["csr"].shape[0] != 4:
        raise 실험오류("단위장 자료형 자기시험 실패")
    if len(set(sum((list(단위) for 단위 in 장["units"]), []))) < 4:
        raise 실험오류("단위장 주소 자기시험 실패")
    분해 = 최소관측분해((1, 2, 1), {(1,): 0, (2,): 1, (1, 2): 2})
    if 분해 != (2, 0):
        raise 실험오류(f"최소 관측조각 분해 자기시험 실패: {분해}")
    return {"verdict": "GLIM3_338A_SELF_TEST_PASS", "tests": 4}


def 연기영수증검증(args: argparse.Namespace) -> dict[str, Any]:
    경로 = 경로들(args)
    if not 경로["smoke"].is_file():
        raise 실험오류("직접발동 전 연기시험 영수증이 없음")
    영수증 = JSON읽기(경로["smoke"])
    if 영수증.get("verdict") != "GLIM3_338A_PIPELINE_SMOKE_PASS":
        raise 실험오류("연기시험 PASS가 없음")
    if 영수증.get("code_sha256") != 파일해시(경로["code"]):
        raise 실험오류("연기시험 뒤 코드가 바뀜")
    if 영수증.get("card_sha256") != 파일해시(경로["card"]):
        raise 실험오류("연기시험 뒤 카드가 바뀜")
    if not 영수증.get("performance_suppressed"):
        raise 실험오류("연기시험에서 성능이 억제되지 않음")
    return 영수증


def 연기시험(args: argparse.Namespace) -> dict[str, Any]:
    시간 = 시계()
    자산 = 조각자산준비(args, 시간)
    무표지 = 무표지점수준비(자산, 4, 시간)
    경로 = 경로들(args)
    결과 = {
        "verdict": "GLIM3_338A_PIPELINE_SMOKE_PASS",
        "code_version": 코드버전,
        "code_sha256": 파일해시(경로["code"]),
        "card_sha256": 파일해시(경로["card"]),
        "frozen_audit": 자산["frozen_audit"],
        "frame_audit": 자산["frame_audit"],
        "graph_audits": {팔: 장["audit"] for 팔, 장 in 자산["graphs"].items()},
        "mapping_audits": {팔: 사상["audit"] for 팔, 사상 in 자산["mappings"].items()},
        "common_valid_coverage": 자산["common_valid_coverage"],
        "label_free_activation": {
            "queries": len(무표지["rows"]),
            "activation_rates": 무표지["activation_rates"],
            "signature_difference_rate": 무표지["signature_difference_rate"],
            "minimum_common_universe": 무표지["minimum_common_universe"],
            "integer_reference_counts": 무표지["integer_reference_counts"],
            "gates": 무표지["gates"],
        },
        "performance_suppressed": True,
        "elapsed_seconds": 시간.경과(),
        "peak_rss_bytes": 최고RSS(),
    }
    결과["result_sha256"] = 원자JSON쓰기(경로["smoke"], 결과)
    진행("SMOKE", verdict=결과["verdict"], elapsed=f"{결과['elapsed_seconds']:.3f}")
    진행("RESULTS", path=경로["smoke"])
    return 결과


def 직접발동실행(args: argparse.Namespace) -> dict[str, Any]:
    연기 = 연기영수증검증(args)
    시간 = 시계()
    자산 = 조각자산준비(args, 시간)
    무표지 = 무표지점수준비(자산, 164, 시간)
    성능 = 성능개봉(자산, 무표지, args.bootstrap_draws, 시간)
    경로 = 경로들(args)
    결과 = {
        "code_version": 코드버전,
        "code_sha256": 파일해시(경로["code"]),
        "card_sha256": 파일해시(경로["card"]),
        "smoke_sha256": 파일해시(경로["smoke"]),
        "frozen_audit": 자산["frozen_audit"],
        "frame_audit": 자산["frame_audit"],
        "entropy_audit": 자산["entropy_audit"],
        "graph_audits": {팔: 장["audit"] for 팔, 장 in 자산["graphs"].items()},
        "mapping_audits": {팔: 사상["audit"] for 팔, 사상 in 자산["mappings"].items()},
        "common_valid_coverage": 자산["common_valid_coverage"],
        "label_free_activation": {
            "queries": len(무표지["rows"]),
            "activation_rates": 무표지["activation_rates"],
            "signature_difference_rate": 무표지["signature_difference_rate"],
            "minimum_common_universe": 무표지["minimum_common_universe"],
            "integer_reference_counts": 무표지["integer_reference_counts"],
            "gates": 무표지["gates"],
        },
        **성능,
        "execution": {
            "elapsed_seconds": 시간.경과(),
            "peak_rss_bytes": 최고RSS(),
            "stop_reason": "completed",
            "hardware": "local CPU",
            "corpus_bytes": 큰바이트,
            "bootstrap_draws": args.bootstrap_draws,
            "smoke_elapsed_seconds": 연기.get("elapsed_seconds"),
        },
        "claim_boundary": (
            "열린 337P 표본의 자동조각 CCTC 평균끌어올림 발견정찰이다. 독립 의미승격, "
            "출력, BPC, GLIM4, packed-XNOR 또는 초중종성 기하우월을 증명하지 않는다."
        ),
        "official_completion_scores": {"learning": 54, "inference": 64, "output": 30, "delta": [0, 0, 0]},
    }
    결과["result_sha256"] = 원자JSON쓰기(경로["results"], 결과)
    진행(
        "VERDICT",
        verdict=결과["verdict"],
        auto_auc=f"{결과['auc']['자동조각']:.6f}",
        deranged_auc=f"{결과['auc']['경계뒤섞기']:.6f}",
        syllable_auc=f"{결과['auc']['한음절']:.6f}",
        human_auc=f"{결과['auc']['사람어절']:.6f}",
        elapsed=f"{결과['execution']['elapsed_seconds']:.3f}",
    )
    진행("RESULTS", path=경로["results"])
    return 결과


def 인수읽기() -> argparse.Namespace:
    파서 = argparse.ArgumentParser(description=__doc__)
    모드 = 파서.add_mutually_exclusive_group(required=True)
    모드.add_argument("--self-test", action="store_true")
    모드.add_argument("--pipeline-smoke", action="store_true")
    모드.add_argument("--activation-scout", action="store_true")
    파서.add_argument("--workspace", default=str(기본작업공간))
    파서.add_argument("--corpus", default=str(기본말뭉치))
    파서.add_argument("--card", default=str(기본카드))
    파서.add_argument("--public-337p-dir", default=str(기본337P공개))
    파서.add_argument("--sealed-337p-dir", default=str(기본337P봉인))
    파서.add_argument("--output-dir", default=str(기본출력))
    파서.add_argument("--bootstrap-draws", type=int, default=붓스트랩횟수)
    인수 = 파서.parse_args()
    if 인수.bootstrap_draws <= 0:
        raise SystemExit("--bootstrap-draws는 양수여야 함")
    return 인수


def main() -> int:
    args = 인수읽기()
    try:
        if args.self_test:
            결과 = 자기시험()
            진행("SELF-TEST", **결과)
            return 0
        if args.pipeline_smoke:
            연기시험(args)
            return 0
        if args.activation_scout:
            직접발동실행(args)
            return 0
        raise 실험오류("실행 모드가 없음")
    except 점수금지 as 오류:
        진행("VERDICT", verdict="GLIM3_338A_NO_SCORE", reason=str(오류))
        return 2
    except 예산미달 as 오류:
        진행("VERDICT", verdict="GLIM3_338A_BUDGET_LIMITED", reason=str(오류))
        return 3
    except Exception as 오류:
        진행("VERDICT", verdict="GLIM3_338A_INVALID", error_type=type(오류).__name__, reason=str(오류))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
