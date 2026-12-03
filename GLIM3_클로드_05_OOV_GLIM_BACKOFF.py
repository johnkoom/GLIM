"""GLIM3_236 미등록 실마리 — 글몸 좌표가 실제로 일하는 자리를 찾는다

235는 이겼지만 글림 기여가 0이었다. 234는 글몸을 '등록어끼리의 의미 유사도'
좌표로 쓰면 무작위 서명보다 나쁘다는 것을 확정했다.

이 판이 묻는 것은 다른 자리다:
  **어휘 밖 단어**가 실마리로 왔을 때. 지금은 그냥 버린다(0점).
  글몸은 가역 주소이므로 미등록어에도 좌표가 있다.
  한국어 미등록어의 다수는 활용·파생형이고, 불규칙 활용은 자음·모음 하나가
  바뀐다 — 문자열로는 다른 글자지만 글몸 비트로는 가깝다.

그래서 결정적 대조군은 **정확 접두 일치**다.
글몸 비트 거리가 접두 일치를 이겨야만 "글림이라서 되는 것"이 된다.
못 이기면 글림 이점은 정확도가 아니라 비용이라는 결론이 확정된다.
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
씨앗 = 23601
어휘상한 = 30000
후보수 = 8
이웃수 = 32
음절폭 = int(sys.argv[2]) if len(sys.argv) > 2 else 2   # 앞 몇 음절을 볼지
비트폭 = 58 * 음절폭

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
    """앞 음절폭 개의 음절을 58비트씩 이어붙인다. 모자라면 0 패딩."""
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
        프로[a] = d

    글몸행렬 = np.zeros((V, 비트폭), dtype=np.uint8)
    for w, i in 번호.items():
        글몸행렬[i] = 글몸펴기(w)
    프로있음 = np.array([어휘[i] in 프로 and len(프로[어휘[i]]) > 0
                        for i in range(V)])

    접두색인 = collections.defaultdict(list)
    for w in 어휘:
        if 프로.get(w):
            접두색인[w[0]].append(w)

    def 글몸최근접(w, M):
        v = 글몸펴기(w)
        if v is None:
            return []
        d = (글몸행렬 != v).sum(axis=1)
        d = np.where(프로있음, d, 10 ** 6)
        k = min(M, int(프로있음.sum()))
        if k == 0:
            return []
        return [어휘[i] for i in np.argpartition(d, k - 1)[:k]]

    def 접두최근접(w, M):
        풀 = 접두색인.get(w[0], [])
        풀 = sorted(풀, key=lambda x: -빈도[x])
        return 풀[:M]

    프로키 = [w for w in 어휘 if 프로.get(w)]

    def 빌리기(이웃들, 후보):
        s = collections.Counter()
        for a2 in 이웃들:
            for t, v in 프로[a2].items():
                s[t] += v
        return {c: s[c] for c in 후보}

    # 오답은 빈도 순위에서 정답 바로 옆에서만 뽑는다.
    # log2 칸은 너무 거칠어 빈도가 새어나갔다(1차 19.71%). 순위 인접이면
    # 후보들의 빈도가 사실상 같아져 빈도·진입차수 대조군이 구조적으로 무력화된다.
    빈도순 = sorted(어휘, key=lambda w: (-빈도[w], w))
    순위 = {w: i for i, w in enumerate(빈도순)}
    창 = 60

    def 인접풀(b):
        i = 순위[b]
        시작 = max(0, i - 창)
        return [w for w in 빈도순[시작:i + 창 + 1] if w != b]

    # 미등록 실마리 질의: a 는 학습 어휘 밖, b 는 등록어
    질의 = []
    for s in 시험문:
        for a, b in zip(s, s[1:]):
            if a not in 번호 and b in 번호 and 글몸펴기(a) is not None:
                질의.append((a, b))
    rng.shuffle(질의)
    질의 = 질의[:1200]

    팔 = ("글몸빌림", "접두빌림", "무작위빌림", "버리기", "진입차수", "빈도")
    미시 = {k: [] for k in 팔}
    실행 = 0
    접두없음 = 0

    for a, b in 질의:
        풀 = 인접풀(b)
        if len(풀) < 후보수 - 1:
            continue
        후보 = [b] + rng.sample(풀, 후보수 - 1)
        rng.shuffle(후보)
        실행 += 1

        점수 = {}
        점수["글몸빌림"] = 빌리기(글몸최근접(a, 이웃수), 후보)
        접 = 접두최근접(a, 이웃수)
        if not 접:
            접두없음 += 1
        점수["접두빌림"] = 빌리기(접, 후보)
        점수["무작위빌림"] = 빌리기(rng.sample(프로키, min(이웃수, len(프로키))), 후보)
        점수["버리기"] = {c: 0 for c in 후보}
        점수["진입차수"] = {c: 진입[c] for c in 후보}
        점수["빈도"] = {c: 빈도[c] for c in 후보}

        for 이름 in 팔:
            값 = 점수[이름]
            최고 = max(값.values())
            선두 = [c for c, v in 값.items() if v == 최고]
            미시[이름].append(int(최고 > 0 and len(선두) == 1 and 선두[0] == b))

    n = max(1, 실행)
    보고 = {
        "문장": len(문장들), "어휘": V, "미등록질의": 실행,
        "접두일치없음": 접두없음,
        "우연선%": round(100 / 후보수, 2),
        "미시정확도%": {k: round(100 * sum(v) / n, 2) for k, v in 미시.items()},
    }
    if 실행 == 0:
        보고["판정"] = "NO_SCORE_NO_QUERY"
        return 보고

    주력 = "글몸빌림"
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
    (뿌리 / f"glim3_236_oov_backoff_{문장수}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['어휘']} 미등록질의 {보고['미등록질의']}")
    for k, v in 보고["미시정확도%"].items():
        print(f"  {k:12s} {v:6.2f}%")
    if "최강대조군대비95%" in 보고:
        print("짝부트 95%:", 보고["짝부트95%"])
        print("최강대조군대비 95%:", 보고["최강대조군대비95%"])
