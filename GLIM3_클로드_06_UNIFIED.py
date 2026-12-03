"""GLIM3_237 통합 — PPMI 빌림 + 글몸 미등록 backoff

235: 등록 실마리에서 40.94%. 강하지만 글림 기여 0.
236: 미등록 실마리에서 글몸 backoff가 접두 일치를 유의하게 이김. 글림 기여 확인.

237은 둘을 한 시스템으로 합쳐 전 질의(등록+미등록)에서 잰다.

  등록 실마리   -> PPMI 프로필 이웃빌림
  미등록 실마리 -> 글몸 앞 3음절 좌표로 최근접 등록어를 찾아 그 PPMI 프로필을 빌림

핵심 대조군 셋:
  글림없음 : 미등록을 버린다(=235 그대로). 이걸 이겨야 글림이 일한 것.
  접두판   : 미등록을 첫 음절 일치로 처리. 이걸 이겨야 '글림이라서'가 된다.
  빈도/진입차수 : 오답을 빈도 순위 인접에서 뽑아 구조적으로 무력화한다.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glim_encoder import encode_syllable  # noqa: E402

뿌리 = Path(__file__).resolve().parent
본문경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")
씨앗 = 23701
어휘상한 = 30000
후보수 = 8
이웃수 = 32
음절폭 = 3
비트폭 = 58 * 음절폭
창 = 60

_캐시: dict[str, np.ndarray | None] = {}


def 음절비트(c: str):
    if c not in _캐시:
        try:
            b = encode_syllable(c)
            v = np.frombuffer(b.encode(), dtype=np.uint8) - ord("0")
            _캐시[c] = v if v.size == 58 else None
        except Exception:
            _캐시[c] = None
    return _캐시[c]


def 글몸펴기(w: str):
    한글 = [c for c in w if 음절비트(c) is not None]
    if not 한글:
        return None
    v = np.zeros(비트폭, dtype=np.uint8)
    for i, c in enumerate(한글[:음절폭]):
        v[i * 58:(i + 1) * 58] = 음절비트(c)
    return v


def 코퍼스읽기(문장수: int):
    문장들 = []
    with io.open(본문경로, encoding="utf-8", errors="ignore") as f:
        for 줄 in f:
            줄 = 줄.strip()
            if len(줄) < 10:
                continue
            문장들.append(줄.split())
            if len(문장들) >= 문장수:
                break
    return 문장들


def 주(문장수: int):
    rng = random.Random(씨앗)
    문장들 = 코퍼스읽기(문장수)
    분할 = int(len(문장들) * 0.8)
    학습문, 시험문 = 문장들[:분할], 문장들[분할:]

    빈도 = collections.Counter()
    for s in 학습문:
        빈도.update(s)
    어휘 = [w for w, _ in 빈도.most_common(어휘상한) if 글몸펴기(w) is not None]
    번호 = {w: i for i, w in enumerate(어휘)}
    V = len(어휘)

    C = collections.defaultdict(collections.Counter)
    진입 = collections.Counter()
    전체 = 0
    for s in 학습문:
        for a, b in zip(s, s[1:]):
            if a in 번호 and b in 번호:
                C[a][b] += 1
                진입[b] += 1
                전체 += 1
    행합 = {a: sum(v.values()) for a, v in C.items()}

    프로 = {}
    for a, 이웃 in C.items():
        d = {}
        for b, n in 이웃.items():
            v = math.log2(n * 전체 / (행합[a] * 진입[b]))
            if v > 0:
                d[b] = v
        if d:
            프로[a] = d

    글몸행렬 = np.zeros((V, 비트폭), dtype=np.uint8)
    for w, i in 번호.items():
        글몸행렬[i] = 글몸펴기(w)
    프로있음 = np.array([어휘[i] in 프로 for i in range(V)])
    프로키 = [w for w in 어휘 if w in 프로]

    역색인 = collections.defaultdict(list)
    for a, d in 프로.items():
        for b in d:
            역색인[b].append(a)

    접두색인 = collections.defaultdict(list)
    for w in 프로키:
        접두색인[w[0]].append(w)

    def 최근접PPMI(a, M):
        점 = collections.Counter()
        for b, va in 프로.get(a, {}).items():
            열 = 역색인[b]
            if len(열) > 3000:
                continue
            for a2 in 열:
                if a2 != a:
                    점[a2] += va * 프로[a2][b]
        return [w for w, _ in 점.most_common(M)]

    def 글몸최근접(w, M):
        v = 글몸펴기(w)
        if v is None:
            return []
        d = (글몸행렬 != v).sum(axis=1)
        d = np.where(프로있음, d, 10 ** 6)
        k = min(M, int(프로있음.sum()))
        return [] if k == 0 else [어휘[i] for i in np.argpartition(d, k - 1)[:k]]

    def 접두최근접(w, M):
        return sorted(접두색인.get(w[0], []), key=lambda x: -빈도[x])[:M]

    def 빌리기(이웃들, 후보):
        s = collections.Counter()
        for a2 in 이웃들:
            for t, v in 프로[a2].items():
                s[t] += v
        return {c: s[c] for c in 후보}

    빈도순 = sorted(어휘, key=lambda w: (-빈도[w], w))
    순위 = {w: i for i, w in enumerate(빈도순)}

    def 인접풀(b):
        i = 순위[b]
        return [w for w in 빈도순[max(0, i - 창):i + 창 + 1] if w != b]

    본쌍 = {(a, b) for a in C for b in C[a]}
    질의 = []
    for s in 시험문:
        for a, b in zip(s, s[1:]):
            if b not in 번호 or 글몸펴기(a) is None:
                continue
            등록 = a in 프로
            if 등록 and (a, b) in 본쌍:
                continue          # 등록 실마리는 미본 쌍만
            질의.append((a, b, 등록))
    rng.shuffle(질의)
    질의 = 질의[:3000]

    팔 = ("글림통합", "글림없음", "접두판", "진입차수", "빈도")
    미시 = {k: [] for k in 팔}
    등록수 = 미등록수 = 0
    부분 = {k: {"등록": [0, 0], "미등록": [0, 0]} for k in 팔}

    for a, b, 등록 in 질의:
        풀 = 인접풀(b)
        if len(풀) < 후보수 - 1:
            continue
        후보 = [b] + rng.sample(풀, 후보수 - 1)
        rng.shuffle(후보)
        칸이름 = "등록" if 등록 else "미등록"
        if 등록:
            등록수 += 1
        else:
            미등록수 += 1

        if 등록:
            공통 = 빌리기(최근접PPMI(a, 이웃수), 후보)
            점수 = {"글림통합": 공통, "글림없음": 공통, "접두판": 공통}
        else:
            점수 = {
                "글림통합": 빌리기(글몸최근접(a, 이웃수), 후보),
                "글림없음": {c: 0 for c in 후보},
                "접두판": 빌리기(접두최근접(a, 이웃수), 후보),
            }
        점수["진입차수"] = {c: 진입[c] for c in 후보}
        점수["빈도"] = {c: 빈도[c] for c in 후보}

        for 이름 in 팔:
            값 = 점수[이름]
            최고 = max(값.values())
            선두 = [c for c, v in 값.items() if v == 최고]
            맞음 = int(최고 > 0 and len(선두) == 1 and 선두[0] == b)
            미시[이름].append(맞음)
            부분[이름][칸이름][0] += 맞음
            부분[이름][칸이름][1] += 1

    n = max(1, 등록수 + 미등록수)
    보고 = {
        "문장": len(문장들), "어휘": V, "질의": n,
        "등록실마리": 등록수, "미등록실마리": 미등록수,
        "미등록비율%": round(100 * 미등록수 / n, 2),
        "우연선%": round(100 / 후보수, 2),
        "전체정확도%": {k: round(100 * sum(v) / n, 2) for k, v in 미시.items()},
        "부분정확도%": {
            k: {c: (round(100 * v[c][0] / v[c][1], 2) if v[c][1] else None)
                for c in ("등록", "미등록")}
            for k, v in 부분.items()},
    }
    if n <= 1:
        보고["판정"] = "NO_SCORE_NO_QUERY"
        return 보고

    주력 = "글림통합"
    브 = random.Random(씨앗 + 7)
    차이 = {k: [] for k in 팔 if k != 주력}
    최강 = []
    for _ in range(2000):
        idx = [브.randrange(n) for _ in range(n)]
        평균 = {k: sum(미시[k][i] for i in idx) / n for k in 팔}
        for k in 차이:
            차이[k].append(평균[주력] - 평균[k])
        최강.append(평균[주력] - max(평균[k] for k in 차이))

    def 구간(v):
        v = sorted(v)
        return [round(100 * v[int(0.025 * len(v))], 2),
                round(100 * v[int(0.975 * len(v))], 2)]

    보고["짝부트95%"] = {k: 구간(v) for k, v in 차이.items()}
    보고["최강대조군대비95%"] = 구간(최강)
    보고["코드SHA256"] = hashlib.sha256(
        Path(__file__).resolve().read_bytes()).hexdigest().upper()
    return 보고


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    보고 = 주(문장수)
    (뿌리 / f"glim3_237_unified_{문장수}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['어휘']} 질의 {보고['질의']} "
          f"(등록 {보고['등록실마리']} / 미등록 {보고['미등록실마리']} = {보고['미등록비율%']}%)")
    print(f"{'팔':10s} {'전체':>8s} {'등록':>8s} {'미등록':>8s}")
    for k in 보고["전체정확도%"]:
        p = 보고["부분정확도%"][k]
        print(f"{k:10s} {보고['전체정확도%'][k]:7.2f}% {str(p['등록']):>8s} {str(p['미등록']):>8s}")
    if "최강대조군대비95%" in 보고:
        print("짝부트 95%:", 보고["짝부트95%"])
        print("최강대조군대비 95%:", 보고["최강대조군대비95%"])
