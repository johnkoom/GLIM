"""GLIM3_224 역할차선 연결장 — 1단계 진단

목적: 129 T1 이진 사건 장부(10,572건)에서 (S,P,O) 삼항을 뽑아
      역할쌍별 분리 카운터 L_SP / L_PO / L_SO 를 세우고,
      (a) 허브가 실제로 차단되는가
      (b) 미본 질의를 만들 수 있는가
      두 가지를 실측한다. 점수는 열지 않는다.

이 단계는 정찰이다. 봉인 등급 하. 학습 파라미터 0, 카운터만.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import sys
from pathlib import Path

뿌리 = Path(__file__).resolve().parent
장부경로 = 뿌리 / "glim3_129_t1_binary_event_ledger.jsonl"


def 장부읽기(경로: Path) -> list[dict]:
    삼항 = []
    with io.open(경로, encoding="utf-8") as f:
        for 줄 in f:
            줄 = 줄.strip()
            if not 줄:
                continue
            r = json.loads(줄)
            삼항.append(
                {
                    "S": r["subject"],
                    "P": r["predicate"],
                    "O": r["object"],
                    "S주소": r["subject_address_hex"],
                    "O주소": r["object_address_hex"],
                    "거리": r["distance"],
                    "문장해시": r["sentence_sha256"],
                }
            )
    return 삼항


def 문서분할(삼항: list[dict]) -> tuple[list[dict], list[dict]]:
    """문장해시 첫 바이트로 학습/시험을 가른다. 문장 누출 0을 구조적으로 보장."""
    학습, 시험 = [], []
    for t in 삼항:
        첫바이트 = int(t["문장해시"][:2], 16)
        (학습 if 첫바이트 < 204 else 시험).append(t)
    return 학습, 시험


def 장세우기(삼항: list[dict]) -> dict[str, collections.Counter]:
    """역할쌍별 분리 카운터. 절대 합치지 않는다."""
    L_SP = collections.Counter()
    L_PO = collections.Counter()
    L_SO = collections.Counter()
    for t in 삼항:
        L_SP[(t["S"], t["P"])] += 1
        L_PO[(t["P"], t["O"])] += 1
        L_SO[(t["S"], t["O"])] += 1
    return {"L_SP": L_SP, "L_PO": L_PO, "L_SO": L_SO}


def 무역할장(삼항: list[dict]) -> collections.Counter:
    """대조군 R4용. 세 역할쌍을 하나의 장에 합쳐 넣는다."""
    C = collections.Counter()
    for t in 삼항:
        C[(t["S"], t["P"])] += 1
        C[(t["P"], t["O"])] += 1
        C[(t["S"], t["O"])] += 1
    return C


def 허브진단(장들: dict, 합산장: collections.Counter) -> dict:
    """분리했을 때와 합쳤을 때 상위 노드가 어떻게 달라지는지."""
    결과 = {}
    for 이름, 장 in 장들.items():
        진입 = collections.Counter()
        진출 = collections.Counter()
        for (a, b), n in 장.items():
            진출[a] += n
            진입[b] += n
        결과[이름] = {
            "간선종": len(장),
            "간선합": sum(장.values()),
            "진출상위": 진출.most_common(10),
            "진입상위": 진입.most_common(10),
        }
    진입 = collections.Counter()
    for (a, b), n in 합산장.items():
        진입[b] += n
    결과["합산장"] = {
        "간선종": len(합산장),
        "간선합": sum(합산장.values()),
        "진입상위": 진입.most_common(10),
    }
    return 결과


def 질의가능성(학습: list[dict], 시험: list[dict], 장들: dict) -> dict:
    """시험 (S,O) 쌍 중
       - 학습에 직접 (S,O)가 0회이고            <- 미본
       - 학습에 S와 O가 각각 등장하며           <- 주소는 아는 낱말
       - 두 홉 경로 S→p→O 가 존재하는          <- 역할차선이 답할 근거가 있음
       질의가 몇 개인지 센다. 0이면 209/210 재현이므로 즉시 중지한다."""
    L_SP, L_PO, L_SO = 장들["L_SP"], 장들["L_PO"], 장들["L_SO"]
    학습S = {s for (s, p) in L_SP}
    학습O = {o for (p, o) in L_PO}
    S별술어 = collections.defaultdict(set)
    for (s, p) in L_SP:
        S별술어[s].add(p)
    술어별O = collections.defaultdict(set)
    for (p, o) in L_PO:
        술어별O[p].add(o)

    통계 = collections.Counter()
    유효질의 = []
    본쌍 = set(L_SO)
    for t in 시험:
        s, o = t["S"], t["O"]
        통계["시험삼항"] += 1
        if s not in 학습S:
            통계["주어미학습"] += 1
            continue
        if o not in 학습O:
            통계["목적어미학습"] += 1
            continue
        if (s, o) in 본쌍:
            통계["직접본쌍"] += 1
            continue
        다리 = {p for p in S별술어[s] if o in 술어별O[p]}
        if not 다리:
            통계["두홉없음"] += 1
            continue
        통계["유효미본질의"] += 1
        유효질의.append({"S": s, "O": o, "P": t["P"], "다리수": len(다리)})
    return {"통계": dict(통계), "표본": 유효질의[:20], "유효수": len(유효질의)}


def 주소검사(삼항: list[dict]) -> dict:
    """같은 표층 낱말이 항상 같은 글몸 주소인지 — 가역 출력의 전제."""
    주소맵 = collections.defaultdict(set)
    for t in 삼항:
        주소맵[t["S"]].add(t["S주소"])
        주소맵[t["O"]].add(t["O주소"])
    다중 = {w: sorted(a) for w, a in 주소맵.items() if len(a) > 1}
    return {"낱말수": len(주소맵), "주소충돌낱말수": len(다중),
            "표본": dict(list(다중.items())[:5])}


def 주(표본율: int = 1) -> dict:
    삼항 = 장부읽기(장부경로)
    if 표본율 > 1:
        삼항 = 삼항[::표본율]
    학습, 시험 = 문서분할(삼항)
    장들 = 장세우기(학습)
    합산 = 무역할장(학습)
    보고 = {
        "장부건수": len(삼항),
        "학습": len(학습),
        "시험": len(시험),
        "허브진단": 허브진단(장들, 합산),
        "질의가능성": 질의가능성(학습, 시험, 장들),
        "주소검사": 주소검사(삼항),
        "장부SHA256": hashlib.sha256(장부경로.read_bytes()).hexdigest().upper(),
    }
    return 보고


if __name__ == "__main__":
    표본율 = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    보고 = 주(표본율)
    이름 = "glim3_224_diag.json" if 표본율 == 1 else f"glim3_224_smoke_{표본율}.json"
    (뿌리 / 이름).write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    q = 보고["질의가능성"]
    print(f"장부 {보고['장부건수']} / 학습 {보고['학습']} / 시험 {보고['시험']}")
    print("질의 통계:", q["통계"])
    print("유효 미본질의:", q["유효수"])
    print("주소충돌 낱말:", 보고["주소검사"]["주소충돌낱말수"], "/", 보고["주소검사"]["낱말수"])
