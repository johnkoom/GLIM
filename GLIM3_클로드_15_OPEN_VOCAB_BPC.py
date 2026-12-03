"""GLIM3 클로드_15 — 문맥 있는 미등록 어절 복원

클로드_11~14에서 글림을 출력축 BPC에 넣으려는 시도가 다섯 번 전부 실패했다.
음절 형제 백오프 3방식 / 문맥 비트맵 거리 / 자모 연쇄 출력분해 / 자모 연쇄
백오프 혼합 / 자모 흐름 문맥. 자모 흐름은 미본 문맥을 698->173으로 75% 줄였지만
BPC로 현금화되지 않았다. 이유는 하나다 — **음절은 어휘가 닫혀 있어 문자열
백오프가 이미 충분하다.**

BPC 축에 글림을 정당하게 넣을 수 없는 이유도 분명하다. 미등록 어절의 확률은
어휘 밖 전체에 대해 정규화되어야 하는데 그 분모를 계산할 수 없다. 임시 재가중으로
숫자를 만들면 그건 모델이 아니라 조작이다. 그래서 이 판은 BPC를 포기하고
**정규화가 필요 없는 축**에서 잰다.

질문: 문맥 h 뒤에 미등록 어절이 왔을 때, 그 자리에 무엇이 왔는지 고를 수 있는가.
  글림판   : 미등록 후보의 글몸 최근접 등록어들이 문맥 h에서 갖는 확률
  접두판   : 첫 음절이 같은 등록어들로 같은 일
  음절철자 : 음절 n-gram 철자확률 (문맥 무시, 표준 hybrid LM의 미등록 처리)
  빈도판   : 후보 어절의 글자 수 기반 사전확률
후보 8개는 시험 구간의 미등록 어절 중 **글자 수가 같은 것**으로 맞춘다.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glim_encoder import encode_syllable  # noqa: E402

뿌리 = Path(__file__).resolve().parent
본문경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")
씨앗 = 24601
어휘상한 = 30000
할인 = 0.75
이웃수 = 16
후보수 = 8
음절폭 = 3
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
    한 = [c for c in w if 음절비트(c) is not None]
    if not 한:
        return None
    v = np.zeros(비트폭, dtype=np.uint8)
    for i, c in enumerate(한[:음절폭]):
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


def 주(문장수: int, N: int):
    시작 = time.time()
    rng = random.Random(씨앗)
    문장들 = 코퍼스읽기(문장수)
    a1 = int(len(문장들) * 0.85)
    학습문, 시험문 = 문장들[:a1], 문장들[a1:]

    빈도 = collections.Counter()
    for s in 학습문:
        빈도.update(s)
    어휘 = [w for w, _ in 빈도.most_common(어휘상한)]
    어휘집합 = set(어휘)
    UNK = "\x00UNK"

    def 치환(s):
        return [w if w in 어휘집합 else UNK for w in s]

    표 = [collections.defaultdict(collections.Counter) for _ in range(N)]
    for s in 학습문:
        z = 치환(s)
        for j, x in enumerate(z):
            for o in range(N):
                if j - o < 0:
                    break
                표[o][tuple(z[j - o:j])][x] += 1
    행합 = [{h: sum(v.values()) for h, v in 표[o].items()} for o in range(N)]
    기호수 = len(어휘) + 1

    def 확률(h, x):
        o = len(h)
        if o == 0:
            표0 = 표[0][()]
            n = 행합[0][()]
            return max(표0.get(x, 0) - 할인, 0) / n + 할인 * len(표0) / n / 기호수
        하위 = 확률(h[1:], x)
        표o = 표[o].get(h)
        if not 표o:
            return 하위
        n = 행합[o][h]
        return max(표o.get(x, 0) - 할인, 0) / n + 할인 * len(표o) / n * 하위

    음N = 5
    음표 = [collections.defaultdict(collections.Counter) for _ in range(음N)]
    for s in 학습문:
        for w in s:
            열 = list(w) + ["\x01"]
            for j, c in enumerate(열):
                for o in range(음N):
                    if j - o < 0:
                        break
                    음표[o][tuple(열[j - o:j])][c] += 1
    음합 = [{h: sum(v.values()) for h, v in 음표[o].items()} for o in range(음N)]
    음기호 = len({c for s in 학습문 for w in s for c in w}) + 1

    def 음확률(h, c):
        o = len(h)
        if o == 0:
            표0 = 음표[0][()]
            n = 음합[0][()]
            return max(표0.get(c, 0) - 할인, 0) / n + 할인 * len(표0) / n / 음기호
        하위 = 음확률(h[1:], c)
        표o = 음표[o].get(h)
        if not 표o:
            return 하위
        n = 음합[o][h]
        return max(표o.get(c, 0) - 할인, 0) / n + 할인 * len(표o) / n * 하위

    def 철자확률(w):
        열 = list(w) + ["\x01"]
        p = 0.0
        for j, c in enumerate(열):
            p += math.log2(max(음확률(tuple(열[max(0, j - 음N + 1):j]), c), 1e-12))
        return p

    유효 = [w for w in 어휘 if 글몸펴기(w) is not None]
    글몸행렬 = np.zeros((len(유효), 비트폭), dtype=np.uint8)
    for i, w in enumerate(유효):
        글몸행렬[i] = 글몸펴기(w)
    접두색인 = collections.defaultdict(list)
    for w in 유효:
        접두색인[w[0]].append(w)

    _g: dict[str, list] = {}

    def 글몸이웃(w):
        if w not in _g:
            v = 글몸펴기(w)
            _g[w] = ([유효[i] for i in
                      np.argpartition((글몸행렬 != v).sum(axis=1), 이웃수)[:이웃수]]
                     if v is not None and len(유효) > 이웃수 else [])
        return _g[w]

    def 접두이웃(w):
        return sorted(접두색인.get(w[0], []), key=lambda x: -빈도[x])[:이웃수]

    학습초 = time.time() - 시작

    # 미등록 어절 자리 수집
    자리 = []
    미등록풀 = collections.defaultdict(set)
    for s in 시험문:
        z = 치환(s)
        for j, w in enumerate(s):
            if z[j] == UNK and 글몸펴기(w) is not None:
                자리.append((tuple(z[max(0, j - N + 1):j]), w))
                미등록풀[len(w)].add(w)
    rng.shuffle(자리)
    자리 = 자리[:1500]

    팔 = ("글림판", "접두판", "음절철자", "빈도판")
    미시 = {k: [] for k in 팔}
    실행 = 0

    def 빌림점수(h, 이웃들):
        return sum(확률(h, a) for a in 이웃들) / len(이웃들) if 이웃들 else 0.0

    t0 = time.time()
    for h, w in 자리:
        풀 = [x for x in 미등록풀[len(w)] if x != w]
        if len(풀) < 후보수 - 1:
            continue
        후보 = [w] + rng.sample(풀, 후보수 - 1)
        rng.shuffle(후보)
        실행 += 1
        점수 = {
            "글림판": {c: 빌림점수(h, 글몸이웃(c)) for c in 후보},
            "접두판": {c: 빌림점수(h, 접두이웃(c)) for c in 후보},
            "음절철자": {c: 철자확률(c) for c in 후보},
            "빈도판": {c: -len(c) for c in 후보},
        }
        for k in 팔:
            v = 점수[k]
            최고 = max(v.values())
            선두 = [c for c, x in v.items() if x == 최고]
            미시[k].append(int(len(선두) == 1 and 선두[0] == w))
    추론초 = time.time() - t0

    n = max(1, 실행)
    보고 = {
        "문장": len(문장들), "어휘": len(어휘), "N": N,
        "학습초": round(학습초, 1),
        "추론_질의당ms": round(1000 * 추론초 / n, 2),
        "미등록자리": 실행, "우연선%": round(100 / 후보수, 2),
        "정확도%": {k: round(100 * sum(v) / n, 2) for k, v in 미시.items()},
    }
    주력 = "글림판"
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
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    보고 = 주(문장수, N)
    (뿌리 / f"glim3_claude15_oov_{문장수}_N{N}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['어휘']} N={N} "
          f"미등록자리 {보고['미등록자리']} 우연선 {보고['우연선%']}%")
    for k, v in 보고["정확도%"].items():
        print(f"  {k:10s} {v:6.2f}%")
    print("최강대조군대비 95%:", 보고["최강대조군대비95%"])
