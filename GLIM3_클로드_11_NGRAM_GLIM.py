"""GLIM3 클로드_11 — 음절 n-gram + 글몸 백오프

클로드_10 부검:
  BPC 4.9933. 거리별 장을 독립으로 보고 선형 혼합했기 때문이다.
  60G 분리차선 원리를 언어모델에 그대로 옮긴 것이 오히려 모델을 약하게 만들었다.
  언어는 '직전 1음절 효과 + 직전 2음절 효과'의 합이 아니라 **연쇄 문맥**이다.

클로드_11:
  문맥 키를 연쇄 튜플로 바꾸고 절대할인 보간 백오프를 쓴다.
  P(x | h) = max(c(h,x)-D, 0)/c(h) + γ(h)·P(x | h[1:])

  글림 자리 — 미본 문맥 h 를 만나면 문자열 백오프로 곧장 잘라내지 않고,
  h 의 마지막 음절을 **글몸 58비트 최근접 음절**로 치환한 형제 문맥 h' 를 찾아
  그 분포를 섞는다. 한글 음절은 자모 하나 차이가 형태 변이인 경우가 많으므로
  '본 적 있는 비슷한 음절'의 통계를 빌릴 수 있다.

  대조군: 글몸 치환 없이 순수 절대할인 백오프만.
          이걸 이겨야 글림이 언어모델에서 일한 것이다.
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
씨앗 = 24201
공백 = "␣"
할인 = 0.75
형제수 = 4
형제방식 = "초성변이"     # 초성변이(이형태) | 종성변이 | 최근접(30k에서 실패)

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


def 코퍼스읽기(문장수: int):
    문장들 = []
    with io.open(본문경로, encoding="utf-8", errors="ignore") as f:
        for 줄 in f:
            줄 = 줄.strip()
            if len(줄) < 10:
                continue
            문장들.append([c if c != " " else 공백 for c in 줄])
            if len(문장들) >= 문장수:
                break
    return 문장들


def 주(문장수: int, N: int, 글몸켬: bool, 문턱: int = 1):
    시작 = time.time()
    rng = random.Random(씨앗)
    문장들 = 코퍼스읽기(문장수)
    a1 = int(len(문장들) * 0.85)
    학습문, 시험문 = 문장들[:a1], 문장들[a1:]

    표 = [collections.defaultdict(collections.Counter) for _ in range(N)]
    for s in 학습문:
        for j, x in enumerate(s):
            for o in range(N):
                if j - o < 0:
                    break
                h = tuple(s[j - o:j])
                표[o][h][x] += 1
    # 학습축 비교를 위한 가지치기: 카운트가 문턱 미만인 항목을 버린다.
    # 101 모델 파라미터가 20,975,992개이므로 표 엔트리 수를 그 아래로 내리고도
    # BPC가 3.5791 밑이면 같은 저장 예산에서 이긴 것이다.
    if 문턱 > 1:
        for o in range(1, N):
            새 = collections.defaultdict(collections.Counter)
            for h, v in 표[o].items():
                남 = collections.Counter({x: c for x, c in v.items() if c >= 문턱})
                if 남:
                    새[h] = 남
            표[o] = 새
    엔트리 = sum(len(v) for o in range(N) for v in 표[o].values())

    행합 = [{h: sum(v.values()) for h, v in 표[o].items()} for o in range(N)]
    어휘 = sorted(표[0][()].keys())
    V = len(어휘)
    학습초 = time.time() - 시작

    한글 = [w for w in 어휘 if 음절비트(w) is not None]
    글몸 = np.zeros((len(한글), 58), dtype=np.uint8)
    for i, w in enumerate(한글):
        글몸[i] = 음절비트(w)
    _형제캐시: dict[str, list] = {}

    # 233 실측: 종성 마스크에서 은/는·을/를·이/가·과/와·으로/로가 전부 합류한다.
    # 형제를 '전체 58비트 최근접'으로 뽑으면 소리만 비슷한 남을 데려온다(30k FAIL).
    # 대신 **초성만 다른 음절** = 한국어 이형태 관계로 제한한다.
    가0, 초수, 중수, 종수 = 0xAC00, 19, 21, 28

    def 자모(c):
        k = ord(c) - 가0
        if not (0 <= k < 초수 * 중수 * 종수):
            return None
        return k // (종수 * 중수), (k // 종수) % 중수, k % 종수

    어휘집합 = set(한글)

    def 형제음절(c):
        if c in _형제캐시:
            return _형제캐시[c]
        결 = []
        j = 자모(c)
        if j is not None:
            초, 중, 종 = j
            if 형제방식 == "초성변이":          # 중성·종성 고정 = 이형태 관계
                후보 = [chr(가0 + (i * 중수 + 중) * 종수 + 종)
                        for i in range(초수) if i != 초]
            elif 형제방식 == "종성변이":
                후보 = [chr(가0 + (초 * 중수 + 중) * 종수 + i)
                        for i in range(종수) if i != 종]
            else:                                # 전체 최근접(30k에서 실패한 방식)
                v = 음절비트(c)
                후보 = []
                if v is not None and len(한글):
                    d = (글몸 != v).sum(axis=1)
                    k = min(형제수 + 1, len(한글))
                    후보 = [한글[i] for i in np.argpartition(d, k - 1)[:k]]
            결 = [x for x in 후보 if x in 어휘집합 and x != c][:형제수]
        _형제캐시[c] = 결
        return 결

    유니 = 표[0][()]
    유니합 = 행합[0][()]

    def 확률(h, x):
        """절대할인 보간 백오프. 긴 문맥부터 재귀."""
        o = len(h)
        if o == 0:
            return max(유니.get(x, 0) - 할인, 0) / 유니합 + \
                   할인 * len(유니) / 유니합 / V
        표o = 표[o].get(h)
        하위 = 확률(h[1:], x)
        if not 표o:
            if 글몸켬 and o >= 1:
                # 문맥의 마지막 음절을 글몸 최근접 형제로 치환해 빌린다
                합 = collections.Counter()
                t = 0
                for c2 in 형제음절(h[-1]):
                    h2 = h[:-1] + (c2,)
                    표2 = 표[o].get(h2)
                    if 표2:
                        합.update(표2)
                        t += 행합[o][h2]
                if t > 0:
                    보 = max(합.get(x, 0) - 할인, 0) / t
                    γ2 = 할인 * len(합) / t
                    return 보 + γ2 * 하위
            return 하위
        n = 행합[o][h]
        γ = 할인 * len(표o) / n
        return max(표o.get(x, 0) - 할인, 0) / n + γ * 하위

    표본 = []
    for s in 시험문:
        for j in range(len(s)):
            표본.append((tuple(s[max(0, j - N + 1):j]), s[j]))
    rng.shuffle(표본)
    표본 = 표본[:4000]

    t0 = time.time()
    비트 = 0.0
    n = top1 = top10 = 0
    미본문맥 = 0
    for h, x in 표본:
        if h and h not in 표[len(h)]:
            미본문맥 += 1
        p = 확률(h, x)
        비트 += -math.log2(max(p, 1e-12))
        점 = {w: 확률(h, w) for w in 어휘}
        전순 = sorted(점.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        top1 += int(전순[0][0] == x)
        top10 += int(any(w == x for w, _ in 전순))
        n += 1
    추론초 = time.time() - t0

    보고 = {
        "문장": len(문장들), "음절어휘": V, "N": N, "글몸백오프": 글몸켬,
        "형제방식": 형제방식, "문턱": 문턱, "표엔트리": 엔트리,
        "학습초": round(학습초, 1),
        "추론_질의당ms": round(1000 * 추론초 / max(1, n), 2),
        "미본최장문맥": 미본문맥, "표본": n,
        "BPC": round(비트 / max(1, n), 4),
        "top1%": round(100 * top1 / max(1, n), 2),
        "top10%": round(100 * top10 / max(1, n), 2),
        "코드SHA256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()).hexdigest().upper(),
    }
    return 보고


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    글몸 = (sys.argv[3] != "0") if len(sys.argv) > 3 else True
    if len(sys.argv) > 4:
        형제방식 = sys.argv[4]
    문턱 = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    보고 = 주(문장수, N, 글몸, 문턱)
    (뿌리 / f"glim3_claude11_ngram_{문장수}_N{N}_{'glim' if 글몸 else 'plain'}.json"
     ).write_text(json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 음절어휘 {보고['음절어휘']} N={N} 글몸백오프={글몸} "
          f"문턱 {보고['문턱']} 엔트리 {보고['표엔트리']:,}")
    print(f"  BPC {보고['BPC']}  top1 {보고['top1%']}%  top10 {보고['top10%']}%  "
          f"(미본최장문맥 {보고['미본최장문맥']}/{보고['표본']})")
