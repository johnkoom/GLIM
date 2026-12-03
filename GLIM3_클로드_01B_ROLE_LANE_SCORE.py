"""GLIM3_224B 역할차선 연결장 — 2단계 채점

미본 (S,O) 질의에서 세 역할차선이 각자 독립으로 다리를 세고,
거부권 + 다수결 + 보류로 답한다. 대조군은 역할을 지운 합산장(R4)이다.

세 차선 (전부 두 홉, 직접 지지 0인 질의만 다룬다):
  A 술어다리   s -SP-> p -PO-> b
  B 주어다리   s -SO-> o -SO<- s' -SO-> b     (같은 목적어를 공유한 주어를 경유)
  C 목적어다리 s -SO-> o <-PO- p -PO-> b      (같은 술어를 공유한 목적어를 경유)

대조군 R4: 위 세 종류를 구분하지 않는 무역할 2홉 경로 수.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import random
from pathlib import Path

뿌리 = Path(__file__).resolve().parent
장부경로 = 뿌리 / "glim3_129_t1_binary_event_ledger.jsonl"
씨앗 = 22401
후보수 = 8


def 장부읽기():
    삼항 = []
    with io.open(장부경로, encoding="utf-8") as f:
        for 줄 in f:
            if 줄.strip():
                r = json.loads(줄)
                삼항.append((r["subject"], r["predicate"], r["object"],
                             r["sentence_sha256"]))
    return 삼항


def 색인만들기(학습):
    ix = {
        "SP": collections.defaultdict(set),   # s -> {p}
        "PS": collections.defaultdict(set),   # p -> {s}
        "PO": collections.defaultdict(set),   # p -> {o}
        "OP": collections.defaultdict(set),   # o -> {p}
        "SO": collections.defaultdict(set),   # s -> {o}
        "OS": collections.defaultdict(set),   # o -> {s}
        "무역할": collections.defaultdict(set),  # x -> {y}  역할 지운 무방향 이웃
    }
    for s, p, o, _ in 학습:
        ix["SP"][s].add(p); ix["PS"][p].add(s)
        ix["PO"][p].add(o); ix["OP"][o].add(p)
        ix["SO"][s].add(o); ix["OS"][o].add(s)
        for a, b in ((s, p), (p, o), (s, o)):
            ix["무역할"][a].add(b); ix["무역할"][b].add(a)
    return ix


def 차선A(ix, s, b):
    """술어다리: s가 취한 술어 중 b를 목적어로 갖는 것의 수."""
    return sum(1 for p in ix["SP"].get(s, ()) if b in ix["PO"].get(p, ()))


def 차선B(ix, s, b):
    """주어다리: s와 목적어를 공유하는 다른 주어 중 b도 목적어로 갖는 것의 수."""
    형제 = set()
    for o in ix["SO"].get(s, ()):
        형제 |= ix["OS"].get(o, set())
    형제.discard(s)
    return sum(1 for s2 in 형제 if b in ix["SO"].get(s2, ()))


def 차선C(ix, s, b):
    """목적어다리: s의 목적어와 술어를 공유하는 다른 목적어가 b인 경로 수."""
    n = 0
    for o in ix["SO"].get(s, ()):
        for p in ix["OP"].get(o, ()):
            if b in ix["PO"].get(p, ()) and b != o:
                n += 1
    return n


def 무역할2홉(ix, s, b):
    """R4 대조군: 역할을 지운 그래프에서 s와 b 사이 2홉 경로 수."""
    이웃 = ix["무역할"].get(s, set())
    return sum(1 for m in 이웃 if b in ix["무역할"].get(m, ()))


def 판정(점수들):
    """거부권 + 다수결 + 보류.
       점수들: {후보: (A,B,C)}
       1) 어떤 차선이 0을 주고 다른 후보엔 양수를 주면 그 후보는 그 차선에서 거부됨.
          모든 차선에서 거부된 후보는 탈락.
       2) 살아남은 후보 중 '차선 최고점 획득 수'가 큰 것을 고른다.
       3) 동점이면 보류."""
    후보들 = list(점수들)
    거부 = {c: 0 for c in 후보들}
    for 축 in range(3):
        값 = {c: 점수들[c][축] for c in 후보들}
        if max(값.values()) > 0:
            for c in 후보들:
                if 값[c] == 0:
                    거부[c] += 1
    생존 = [c for c in 후보들 if 거부[c] < 3]
    if not 생존:
        return None, "전원거부"
    승수 = {c: 0 for c in 생존}
    for 축 in range(3):
        값 = {c: 점수들[c][축] for c in 생존}
        최고 = max(값.values())
        if 최고 > 0:
            for c in 생존:
                if 값[c] == 최고:
                    승수[c] += 1
    최고승 = max(승수.values())
    선두 = [c for c in 생존 if 승수[c] == 최고승]
    if 최고승 == 0 or len(선두) != 1:
        return None, "동점보류"
    return 선두[0], "응답"


def 단일최고(값맵):
    """대조군용 단일 점수 argmax. 공동최고는 보류."""
    최고 = max(값맵.values())
    선두 = [c for c, v in 값맵.items() if v == 최고]
    if 최고 <= 0 or len(선두) != 1:
        return None
    return 선두[0]


def 주():
    삼항 = 장부읽기()
    학습 = [t for t in 삼항 if int(t[3][:2], 16) < 204]
    시험 = [t for t in 삼항 if int(t[3][:2], 16) >= 204]
    ix = 색인만들기(학습)

    학습주어 = set(ix["SP"])
    학습목적어 = set(ix["OP"])
    본SO = {(s, o) for s in ix["SO"] for o in ix["SO"][s]}

    진입차수 = collections.Counter()
    빈도 = collections.Counter()
    for s, p, o, _ in 학습:
        진입차수[o] += 1
        for w in (s, p, o):
            빈도[w] += 1

    rng = random.Random(씨앗)
    목적어풀 = sorted(학습목적어)

    질의들 = []
    for s, p, o, _ in 시험:
        if s not in 학습주어 or o not in 학습목적어:
            continue
        if (s, o) in 본SO:
            continue
        if 차선A(ix, s, o) == 0 and 차선B(ix, s, o) == 0 and 차선C(ix, s, o) == 0:
            continue
        질의들.append((s, p, o))

    def 빈도칸(w):
        return (진입차수[w]).bit_length() - 1   # floor(log2)

    칸별목적어 = collections.defaultdict(list)
    for b in 목적어풀:
        칸별목적어[빈도칸(b)].append(b)

    def 오답뽑기(s, o, 어렵게):
        """오답은 정답과 같은 floor(log2 진입차수) 칸에서만 뽑는다.
           빈도·진입차수 대조군이 후보 구별에 쓸 정보를 구조적으로 제거한다."""
        후보 = []
        풀 = 칸별목적어[빈도칸(o)][:]
        rng.shuffle(풀)
        for b in 풀:
            if len(후보) >= 후보수 - 1:
                break
            if b == o or (s, b) in 본SO:
                continue
            if 어렵게:
                if 차선A(ix, s, b) + 차선B(ix, s, b) + 차선C(ix, s, b) == 0:
                    continue
            후보.append(b)
        return 후보

    보고 = {"질의수": len(질의들), "학습": len(학습), "시험": len(시험)}

    팔이름 = ("역할차선", "R4합산2홉", "진입차수", "빈도", "차선A단독")

    for 난이도, 어렵게 in (("쉬움_무작위오답", False), ("어려움_오답도2홉양성", True)):
        기록 = {"응답": 0, "정답": 0, "보류": 0, "질의": 0}
        대조 = {k: {"응답": 0, "정답": 0} for k in
                ("R4합산2홉", "진입차수", "빈도", "차선A단독")}
        미시 = {k: [] for k in 팔이름}   # 질의별 0/1, 보류=0 (공정 비교용)
        for s, p, o in 질의들:
            오답 = 오답뽑기(s, o, 어렵게)
            if len(오답) < 후보수 - 1:
                continue
            후보 = [o] + 오답
            rng.shuffle(후보)
            기록["질의"] += 1

            점수 = {b: (차선A(ix, s, b), 차선B(ix, s, b), 차선C(ix, s, b))
                    for b in 후보}
            고른, 사유 = 판정(점수)
            if 고른 is None:
                기록["보류"] += 1
                미시["역할차선"].append(0)
            else:
                기록["응답"] += 1
                기록["정답"] += int(고른 == o)
                미시["역할차선"].append(int(고른 == o))

            for 이름, 값맵 in (
                ("R4합산2홉", {b: 무역할2홉(ix, s, b) for b in 후보}),
                ("진입차수", {b: 진입차수[b] for b in 후보}),
                ("빈도", {b: 빈도[b] for b in 후보}),
                ("차선A단독", {b: 점수[b][0] for b in 후보}),
            ):
                고른2 = 단일최고(값맵)
                if 고른2 is not None:
                    대조[이름]["응답"] += 1
                    대조[이름]["정답"] += int(고른2 == o)
                미시[이름].append(int(고른2 == o) if 고른2 is not None else 0)

        def 율(정, 응):
            return round(100.0 * 정 / 응, 2) if 응 else None

        # 짝부트스트랩: 같은 질의를 재표집해 역할차선 − 최강대조군 차이의 95% 구간
        n = len(미시["역할차선"])
        브 = random.Random(씨앗 + 7)
        차이표본 = {k: [] for k in 팔이름 if k != "역할차선"}
        최강차이 = []
        for _ in range(2000):
            idx = [브.randrange(n) for _ in range(n)]
            평균 = {k: sum(미시[k][i] for i in idx) / n for k in 팔이름}
            for k in 차이표본:
                차이표본[k].append(평균["역할차선"] - 평균[k])
            최강차이.append(평균["역할차선"] - max(평균[k] for k in 차이표본))

        def 구간(v):
            v = sorted(v)
            return [round(100 * v[int(0.025 * len(v))], 2),
                    round(100 * v[int(0.975 * len(v))], 2)]

        보고[난이도] = {
            "질의": 기록["질의"],
            "미시정확도%": {k: round(100 * sum(미시[k]) / n, 2) for k in 팔이름},
            "짝부트스트랩95%": {k: 구간(v) for k, v in 차이표본.items()},
            "최강대조군대비95%": 구간(최강차이),
            "역할차선": {
                "응답": 기록["응답"],
                "보류": 기록["보류"],
                "커버리지%": 율(기록["응답"], 기록["질의"]),
                "정밀도%": 율(기록["정답"], 기록["응답"]),
            },
            "대조군": {
                k: {"응답": v["응답"],
                    "커버리지%": 율(v["응답"], 기록["질의"]),
                    "정밀도%": 율(v["정답"], v["응답"])}
                for k, v in 대조.items()
            },
            "우연선%": round(100.0 / 후보수, 2),
        }

    보고["장부SHA256"] = hashlib.sha256(장부경로.read_bytes()).hexdigest().upper()
    보고["코드SHA256"] = hashlib.sha256(
        Path(__file__).resolve().read_bytes()).hexdigest().upper()
    return 보고


if __name__ == "__main__":
    보고 = 주()
    (뿌리 / "glim3_224b_score.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print("질의수", 보고["질의수"])
    for 난이도 in ("쉬움_무작위오답", "어려움_오답도2홉양성"):
        r = 보고[난이도]
        print(f"\n[{난이도}] 질의 {r['질의']} / 우연선 {r['우연선%']}%")
        v = r["역할차선"]
        print(f"  역할차선  커버 {v['커버리지%']}%  정밀 {v['정밀도%']}%  (응답 {v['응답']}, 보류 {v['보류']})")
        for k, c in r["대조군"].items():
            print(f"  {k:10s} 커버 {c['커버리지%']}%  정밀 {c['정밀도%']}%")
