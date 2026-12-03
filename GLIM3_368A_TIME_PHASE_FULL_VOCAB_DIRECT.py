#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 368A — 실제 날짜 시간위상의 독립 전체어휘 조준력을 검사한다.

역사
----
368R은 첫 원시신문 멤버의 점수 비의존 16행에서 직접쌍 0 정답 양수 16/16,
낱말별 위상이동에 14승 2패를 얻었다. 이 실행기는 다른 원시신문 멤버에서
정답 주변 후보를 만들지 않고 과거 지원을 가진 전체어휘를 모두 순위화한다.

글몸은 exact 낱말주소와 위상이동 씨앗에만 쓰며, 글몸 비트닮음은 의미점수에
들어가지 않는다. 학습은 과거 기사 날짜비트를 켜는 국소 쓰기뿐이다.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import datetime as dt
import hashlib
import json
from pathlib import Path
import random
import re
import time
from typing import Any
import zipfile

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137


코드버전 = "GLIM3_368A_TIME_PHASE_FULL_VOCAB_DIRECT_V1"
자료경로 = Path(r"D:\COPURS_말뭉치\NIKL_NEWSPAPER_2025_v1.0.zip")
자료멤버 = "NIKL_NEWSPAPER_2025_v1.0/NIRW2500000002.json"
카드경로 = Path("GLIM3_368A_실제날짜_시간위상_독립전체어휘직접카드.md")
출력경로 = Path("_glim3_368a_local")
한글 = re.compile(r"[^가-힣]+")
고리폭 = 28
주소캐시: dict[str, bytes] = {}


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


def 고유낱말(문자열: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(낱말 for 낱말 in 한글.sub(" ", 문자열).split() if 낱말))


def 날짜서수(문자열: Any) -> int | None:
    try:
        return dt.datetime.strptime(str(문자열), "%Y%m%d").date().toordinal()
    except (TypeError, ValueError):
        return None


def 주소(낱말: str, 역주소: dict[bytes, str]) -> bytes:
    값 = 주소캐시.get(낱말)
    if 값 is None:
        값 = g137.word_address(낱말)
        주소캐시[낱말] = 값
    앞 = 역주소.setdefault(값, 낱말)
    if 앞 != 낱말 or g137.restore_word(값) != 낱말:
        raise RuntimeError("exact GLIM 낱말주소 충돌 또는 왕복오류")
    return 값


def 원형이동(값: int, 이동: int, 폭: int = 고리폭) -> int:
    마스크 = (1 << 폭) - 1
    이동 %= 폭
    return ((값 << 이동) | (값 >> (폭 - 이동))) & 마스크


def 이동량(낱말: str, 역주소: dict[bytes, str]) -> int:
    씨앗 = hashlib.sha256(b"368R-PHASE-0|" + 주소(낱말, 역주소)).digest()
    return 1 + int.from_bytes(씨앗[:8], "big") % (고리폭 - 1)


def 시간점수(표적고리: int, 질의고리: int) -> int:
    생값 = 고리폭 * (표적고리 & 질의고리).bit_count()
    생값 -= 표적고리.bit_count() * 질의고리.bit_count()
    return max(0, 생값)


def 읽기(최대문서: int) -> tuple[list[tuple[int, str, tuple[str, ...], tuple[str, ...]]], dict[str, Any]]:
    with zipfile.ZipFile(자료경로) as 압축:
        정보 = 압축.getinfo(자료멤버)
        with 압축.open(자료멤버) as 손잡이:
            자료 = json.load(손잡이)
    문서들 = []
    날짜오류 = 빈문서 = 0
    for 문서 in 자료.get("document", []):
        날짜 = 날짜서수(문서.get("metadata", {}).get("date"))
        문단들 = list(문서.get("paragraph", []))
        if 날짜 is None:
            날짜오류 += 1
            continue
        if not 문단들:
            빈문서 += 1
            continue
        제목 = 고유낱말(str(문단들[0].get("form", "")))
        본문 = 고유낱말(" ".join(str(문단.get("form", "")) for 문단 in 문단들))
        if len(제목) < 2 or not 본문:
            빈문서 += 1
            continue
        문서들.append((날짜, str(문서.get("id", "")), 제목, 본문))
    문서들.sort(key=lambda 행: (행[0], 행[1]))
    문서들 = 문서들[:최대문서]
    return 문서들, {
        "member": 자료멤버,
        "member_crc32": int(정보.CRC),
        "member_uncompressed_bytes": int(정보.file_size),
        "member_compressed_bytes": int(정보.compress_size),
        "documents_used": len(문서들),
        "invalid_dates": 날짜오류,
        "empty_or_short_documents": 빈문서,
    }


def 고리(날짜들: set[int], 오늘: int) -> int:
    값 = 0
    for 날짜 in 날짜들:
        차이 = 오늘 - 날짜
        if 1 <= 차이 <= 고리폭:
            값 |= 1 << (차이 - 1)
    return 값


def 가능행들(문서들: list[tuple[int, str, tuple[str, ...], tuple[str, ...]]]) -> list[dict[str, Any]]:
    낱말문서: dict[str, set[int]] = defaultdict(set)
    낱말날짜: dict[str, set[int]] = defaultdict(set)
    결과: list[dict[str, Any]] = []
    문서번호 = 0
    시작 = 0
    while 시작 < len(문서들):
        오늘 = 문서들[시작][0]
        끝 = 시작
        while 끝 < len(문서들) and 문서들[끝][0] == 오늘:
            끝 += 1
        for _, 문서ID, 제목, _ in 문서들[시작:끝]:
            제목고리 = {낱말: 고리(낱말날짜.get(낱말, set()), 오늘) for 낱말 in 제목}
            for 정답 in 제목:
                if len(낱말문서.get(정답, set())) < 4 or 제목고리[정답].bit_count() < 2:
                    continue
                질의 = tuple(낱말 for 낱말 in 제목 if 낱말 != 정답 and 제목고리.get(낱말, 0))
                if not 질의:
                    continue
                정답문서 = 낱말문서[정답]
                if any(정답문서 & 낱말문서[낱말] for 낱말 in 질의):
                    continue
                행해시 = hashlib.sha256(f"368A-ROW|{문서ID}|{정답}".encode()).hexdigest()
                결과.append({
                    "row_sha256": 행해시,
                    "date_ordinal": 오늘,
                    "document_id": 문서ID,
                    "target": 정답,
                    "query": 질의,
                })
        for _, _, _, 본문 in 문서들[시작:끝]:
            for 낱말 in 본문:
                낱말문서[낱말].add(문서번호)
                낱말날짜[낱말].add(오늘)
            문서번호 += 1
        시작 = 끝
    결과.sort(key=lambda 행: 행["row_sha256"])
    return 결과


def AUC(표적점수: int, 후보점수들: list[tuple[str, int]], 정답: str) -> float:
    낮음 = 동점 = 분모 = 0
    for 낱말, 점수 in 후보점수들:
        if 낱말 == 정답:
            continue
        분모 += 1
        낮음 += int(점수 < 표적점수)
        동점 += int(점수 == 표적점수)
    return (낮음 + 0.5 * 동점) / max(1, 분모)


def 행채점(
    선택행들: list[dict[str, Any]],
    문서들: list[tuple[int, str, tuple[str, ...], tuple[str, ...]]],
    역주소: dict[bytes, str],
) -> tuple[list[dict[str, Any]], int]:
    날짜행: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for 행 in 선택행들:
        날짜행[int(행["date_ordinal"])].append(행)
    낱말문서: dict[str, set[int]] = defaultdict(set)
    날짜낱말: dict[int, set[str]] = defaultdict(set)
    결과 = []
    직접쌍오류 = 0
    문서번호 = 0
    시작 = 0
    while 시작 < len(문서들):
        오늘 = 문서들[시작][0]
        끝 = 시작
        while 끝 < len(문서들) and 문서들[끝][0] == 오늘:
            끝 += 1
        if 오늘 in 날짜행:
            고리표: dict[str, int] = defaultdict(int)
            for 차이 in range(1, 고리폭 + 1):
                for 낱말 in 날짜낱말.get(오늘 - 차이, set()):
                    고리표[낱말] |= 1 << (차이 - 1)
            후보 = sorted(
                낱말 for 낱말, 문서집합 in 낱말문서.items()
                if len(문서집합) >= 4 and 고리표.get(낱말, 0).bit_count() >= 2
            )
            후보정보 = []
            for 낱말 in 후보:
                낱말고리 = 고리표[낱말]
                최근 = (낱말고리 & -낱말고리).bit_length()
                후보정보.append((
                    낱말,
                    낱말고리,
                    원형이동(낱말고리, 이동량(낱말, 역주소)),
                    len(낱말문서[낱말]),
                    낱말고리.bit_count(),
                    -최근,
                ))
            for 행 in 날짜행[오늘]:
                정답 = str(행["target"])
                질의 = tuple(행["query"])
                if any(낱말문서[정답] & 낱말문서[낱말] for 낱말 in 질의):
                    직접쌍오류 += 1
                질의고리 = 0
                위상질의고리 = 0
                for 낱말 in 질의:
                    질의고리 |= 고리표.get(낱말, 0)
                    낱말고리 = 고리표.get(낱말, 0)
                    위상질의고리 |= 원형이동(낱말고리, 이동량(낱말, 역주소))
                팔점수: dict[str, list[tuple[str, int]]] = {
                    "main": [], "phase": [], "frequency": [], "active_days": [], "recency": []
                }
                for 낱말, 낱말고리, 위상고리, 빈도, 출현일, 최근 in 후보정보:
                    팔점수["main"].append((낱말, 시간점수(낱말고리, 질의고리)))
                    팔점수["phase"].append((낱말, 시간점수(위상고리, 위상질의고리)))
                    팔점수["frequency"].append((낱말, 빈도))
                    팔점수["active_days"].append((낱말, 출현일))
                    팔점수["recency"].append((낱말, 최근))
                표적점수 = {
                    이름: next((점수 for 낱말, 점수 in 점수들 if 낱말 == 정답), 0)
                    for 이름, 점수들 in 팔점수.items()
                }
                결과.append({
                    "row_sha256": 행["row_sha256"],
                    "date": dt.date.fromordinal(오늘).isoformat(),
                    "document_id": 행["document_id"],
                    "target": 정답,
                    "query_count": len(질의),
                    "candidate_count": len(후보),
                    "target_positive": 표적점수["main"] > 0,
                    "target_scores": 표적점수,
                    "auc": {
                        이름: AUC(표적점수[이름], 점수들, 정답)
                        for 이름, 점수들 in 팔점수.items()
                    },
                })
        for _, _, _, 본문 in 문서들[시작:끝]:
            for 낱말 in 본문:
                낱말문서[낱말].add(문서번호)
                날짜낱말[오늘].add(낱말)
            문서번호 += 1
        시작 = 끝
    결과.sort(key=lambda 행: 행["row_sha256"])
    return 결과, 직접쌍오류


def 붓스트랩(차이들: list[float], 횟수: int = 20_000) -> tuple[float, float]:
    난수 = random.Random(3682026)
    n = len(차이들)
    표본 = []
    for _ in range(횟수):
        표본.append(sum(차이들[난수.randrange(n)] for _ in range(n)) / n)
    표본.sort()
    return 표본[int(0.025 * 횟수)], 표본[int(0.975 * 횟수) - 1]


def 실행(args: argparse.Namespace) -> dict[str, Any]:
    시작 = time.perf_counter()
    주소캐시.clear()
    문서상한 = 1024 if args.smoke else args.max_documents
    행상한 = 8 if args.smoke else args.rows
    문서들, 입력감사 = 읽기(문서상한)
    가능 = 가능행들(문서들)
    선택 = 가능[:행상한]
    역주소: dict[bytes, str] = {}
    행들, 직접쌍오류 = 행채점(선택, 문서들, 역주소)
    결과: dict[str, Any] = {
        "code_version": 코드버전,
        "mode": "actual_type_smoke" if args.smoke else "independent_full_vocab_direct",
        "code_sha256": 파일해시(Path(__file__)),
        "card_sha256": 파일해시(카드경로),
        "zip_path": str(자료경로),
        "input_audit": 입력감사,
        "eligible_rows": len(가능),
        "selected_rows": len(선택),
        "scored_rows": len(행들),
        "direct_pair_leak_errors": 직접쌍오류,
        "exact_glim_addresses": len(역주소),
        "address_errors": 0,
        "backprop_used": False,
        "float_learning_used": False,
        "external_pretrained_model_used": False,
        "cctc_used": False,
        "elapsed_seconds": time.perf_counter() - 시작,
        "rows": 행들,
    }
    if args.smoke:
        결과["verdict"] = "GLIM3_368A_ACTUAL_TYPE_SMOKE_NO_SCORE"
        결과["gates"] = {"terminal_json_reached": True}
        return 결과
    팔들 = ("main", "phase", "frequency", "active_days", "recency")
    평균AUC = {
        팔: sum(float(행["auc"][팔]) for 행 in 행들) / max(1, len(행들))
        for 팔 in 팔들
    }
    대조 = max(팔들[1:], key=lambda 팔: 평균AUC[팔])
    차이들 = [float(행["auc"]["main"]) - float(행["auc"][대조]) for 행 in 행들]
    구간 = 붓스트랩(차이들) if 차이들 else (0.0, 0.0)
    양수율 = sum(bool(행["target_positive"]) for 행 in 행들) / max(1, len(행들))
    최소후보 = min((int(행["candidate_count"]) for 행 in 행들), default=0)
    관문 = {
        "G1_contract_address_causal_direct_pair_errors_eq_0": (
            int(입력감사["invalid_dates"]) == 0 and 직접쌍오류 == 0
        ),
        "G2_rows_128_and_candidates_ge_1024": len(행들) == args.rows and 최소후보 >= 1024,
        "G3_target_positive_rate_ge_025": 양수율 >= 0.25,
        "G4_main_auc_ge_060": 평균AUC["main"] >= 0.60,
        "G5_main_minus_strongest_ge_005_and_bootstrap_lower_gt_0": (
            평균AUC["main"] - 평균AUC[대조] >= 0.05 and 구간[0] > 0.0
        ),
    }
    실패 = [이름 for 이름, 통과 in 관문.items() if not 통과]
    결과.update({
        "mean_auc": 평균AUC,
        "strongest_control": 대조,
        "main_minus_strongest": 평균AUC["main"] - 평균AUC[대조],
        "bootstrap_95": list(구간),
        "target_positive_rate": 양수율,
        "minimum_candidate_count": 최소후보,
        "gates": 관문,
        "failed_gates": 실패,
        "verdict": (
            "GLIM3_368A_TIME_PHASE_INDEPENDENT_FULL_VOCAB_PASS"
            if not 실패 else "GLIM3_368A_TIME_PHASE_INDEPENDENT_FULL_VOCAB_FAIL"
        ),
        "claim_boundary": (
            "독립 전체어휘에서 시간위상 조준력만 판정한다. 일반 의미·학습 100점·"
            "출력·자유생성·글림 전용 하드웨어 우위는 판정하지 않는다."
        ),
    })
    return 결과


def 인수() -> argparse.Namespace:
    파서 = argparse.ArgumentParser()
    파서.add_argument("--smoke", action="store_true")
    파서.add_argument("--max-documents", type=int, default=6000)
    파서.add_argument("--rows", type=int, default=128)
    파서.add_argument("--output-dir", type=Path, default=출력경로)
    return 파서.parse_args()


def main() -> None:
    args = 인수()
    결과 = 실행(args)
    이름 = "glim3_368a_smoke.json" if args.smoke else "glim3_368a_independent_full_vocab_results.json"
    경로 = args.output_dir / 이름
    원자JSON(결과, 경로)
    print(
        "[VERDICT]",
        f"verdict={결과['verdict']}",
        f"rows={결과['scored_rows']}",
        f"elapsed={결과['elapsed_seconds']:.3f}",
        f"path={경로}",
        flush=True,
    )
    if not args.smoke and 결과.get("failed_gates"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
