"""GLIM3 클로드_14 — 자모 흐름 언어모델

클로드_13 부검:
  출력만 자모로 쪼개고 문맥은 음절 열 그대로 두었다. 그래서 음절 문맥이 미본이면
  자모 문맥도 똑같이 미본이었고 이득이 0이었다. 쪼개야 할 것은 출력이 아니라
  **문맥**이었다.

클로드_14:
  글을 자모 흐름으로 편다. 글몸이 애초에 자모 슬롯이므로 이것이 글림 네이티브
  표현이다.

    먹었다  ->  ㅁ ㅓ ㄱ | ㅇ ㅓ ㅆ | ㄷ ㅏ _

  기호는 초19+중21+종28+특수 = 70 남짓. 음절 1,783개의 1/25다.
  같은 길이의 문맥이라도 조합이 훨씬 촘촘해져 **미본 문맥이 급감**한다.
  음절 확률은 세 자모 확률의 곱으로 되돌린다(가역 조립).

    P(음절) = P(초|h) · P(중|h,초) · P(종|h,초,중)

  BPC는 음절당 비트로 재므로 클로드_11·13과 같은 축에서 비교된다.

대조군: 같은 코퍼스·분할·표본에서 음절 단위 n-gram(클로드_11 방식).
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

뿌리 = Path(__file__).resolve().parent
본문경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")
씨앗 = 24501
할인 = 0.75
가0, 초수, 중수, 종수 = 0xAC00, 19, 21, 28


def 분해(c: str):
    k = ord(c) - 가0 if len(c) == 1 else -1
    if not (0 <= k < 초수 * 중수 * 종수):
        return None
    return k // (종수 * 중수), (k // 종수) % 중수, k % 종수


def 자모화(문장: str):
    """문장 -> 자모 토큰 열. 음절 하나는 정확히 3토큰(가역)."""
    out = []
    for c in 문장:
        d = 분해(c)
        if d is None:
            out.append(("X", c))
        else:
            out.append(("초", d[0]))
            out.append(("중", d[1]))
            out.append(("종", d[2]))
    return out


def 코퍼스읽기(문장수: int):
    문장들 = []
    with io.open(본문경로, encoding="utf-8", errors="ignore") as f:
        for 줄 in f:
            줄 = 줄.strip()
            if len(줄) < 10:
                continue
            문장들.append(줄)
            if len(문장들) >= 문장수:
                break
    return 문장들


class 백오프:
    def __init__(self, N, 기호수):
        self.N = N
        self.기호수 = 기호수
        self.표 = [collections.defaultdict(collections.Counter) for _ in range(N)]
        self.합 = [dict() for _ in range(N)]

    def 넣기(self, 열, i, x):
        for o in range(self.N):
            if i - o < 0:
                break
            self.표[o][tuple(열[i - o:i])][x] += 1

    def 굳히기(self):
        for o in range(self.N):
            self.합[o] = {h: sum(v.values()) for h, v in self.표[o].items()}

    def 엔트리(self):
        return sum(len(v) for o in range(self.N) for v in self.표[o].values())

    def 확률(self, h, x):
        o = len(h)
        if o == 0:
            표0 = self.표[0][()]
            n = self.합[0][()]
            return max(표0.get(x, 0) - 할인, 0) / n + 할인 * len(표0) / n / self.기호수
        하위 = self.확률(h[1:], x)
        표o = self.표[o].get(h)
        if not 표o:
            return 하위
        n = self.합[o][h]
        return max(표o.get(x, 0) - 할인, 0) / n + 할인 * len(표o) / n * 하위

    def 미본(self, h):
        return len(h) > 0 and h not in self.표[len(h)]


def 주(문장수: int, N: int, 방식: str):
    시작 = time.time()
    rng = random.Random(씨앗)
    원문 = 코퍼스읽기(문장수)
    a1 = int(len(원문) * 0.85)
    학습문, 시험문 = 원문[:a1], 원문[a1:]

    if 방식 == "자모흐름":
        기호집합 = set()
        열들 = []
        for s in 학습문:
            z = 자모화(s)
            열들.append(z)
            기호집합.update(z)
        M = 백오프(N, len(기호집합))
        for z in 열들:
            for i in range(len(z)):
                M.넣기(z, i, z[i])
        M.굳히기()
        엔트리 = M.엔트리()

        def 음절확률(앞자모, x):
            d = 분해(x)
            h = tuple(앞자모[-(N - 1):])
            if d is None:
                return M.확률(h, ("X", x))
            초, 중, 종 = d
            p = M.확률(h, ("초", 초))
            h2 = tuple(list(h)[-(N - 2):] + [("초", 초)])
            p *= M.확률(h2, ("중", 중))
            h3 = tuple(list(h)[-(N - 3):] + [("초", 초), ("중", 중)])
            p *= M.확률(h3, ("종", 종))
            return p

        def 앞자모만들기(앞음절):
            z = []
            for c in 앞음절:
                z.extend(자모화(c))
            return z

        미본재기 = lambda h: M.미본(tuple(h[-(N - 1):]))
    else:
        어휘 = sorted({c for s in 학습문 for c in s})
        M = 백오프(N, len(어휘))
        for s in 학습문:
            열 = list(s)
            for i in range(len(열)):
                M.넣기(열, i, 열[i])
        M.굳히기()
        엔트리 = M.엔트리()

        def 음절확률(앞음절, x):
            return M.확률(tuple(앞음절[-(N - 1):]), x)

        def 앞자모만들기(앞음절):
            return list(앞음절)

        미본재기 = lambda h: M.미본(tuple(h[-(N - 1):]))

    학습초 = time.time() - 시작
    어휘 = sorted({c for s in 학습문 for c in s})

    표본 = []
    문맥음절 = 6
    for s in 시험문:
        for j in range(len(s)):
            표본.append((s[max(0, j - 문맥음절):j], s[j]))
    rng.shuffle(표본)
    표본 = 표본[:1500]

    t0 = time.time()
    비트 = 0.0
    n = top1 = top10 = 미본 = 0
    for 앞, x in 표본:
        h = 앞자모만들기(앞)
        if 미본재기(h):
            미본 += 1
        비트 += -math.log2(max(음절확률(h, x), 1e-12))
        점 = {w: 음절확률(h, w) for w in 어휘}
        전순 = sorted(점.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        top1 += int(전순[0][0] == x)
        top10 += int(any(w == x for w, _ in 전순))
        n += 1
    추론초 = time.time() - t0

    return {
        "문장": len(원문), "음절어휘": len(어휘), "N": N, "방식": 방식,
        "표엔트리": 엔트리, "학습초": round(학습초, 1),
        "추론_질의당ms": round(1000 * 추론초 / max(1, n), 2),
        "미본최장문맥": 미본, "표본": n,
        "BPC": round(비트 / max(1, n), 4),
        "top1%": round(100 * top1 / max(1, n), 2),
        "top10%": round(100 * top10 / max(1, n), 2),
        "코드SHA256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()).hexdigest().upper(),
    }


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    방식 = sys.argv[3] if len(sys.argv) > 3 else "자모흐름"
    보고 = 주(문장수, N, 방식)
    (뿌리 / f"glim3_claude14_{문장수}_N{N}_{방식}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['음절어휘']} N={N} 방식={방식} "
          f"엔트리 {보고['표엔트리']:,} 미본 {보고['미본최장문맥']}/{보고['표본']} "
          f"추론 {보고['추론_질의당ms']}ms")
    print(f"  BPC {보고['BPC']}  top1 {보고['top1%']}%  top10 {보고['top10%']}%")
