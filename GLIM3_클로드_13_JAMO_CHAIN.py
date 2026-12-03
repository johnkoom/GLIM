"""GLIM3 클로드_13 — 자모 연쇄 분해 언어모델 (글림 네이티브 출력)

지금까지 글몸을 '거리 좌표'로만 썼고 전부 졌다. 아직 안 쓴 이점이 하나 남았다 —
**가역 분해**. 글몸 58비트는 초성·중성·종성 슬롯으로 완전히 갈라져 있고,
음절 하나는 그 세 값의 조합으로 정확히 복원된다.

그래서 출력을 '어휘 1,783개 중 하나 고르기'가 아니라 **세 단계 조립**으로 바꾼다.

    P(x | h) = P(초 | h) · P(중 | h,초) · P(종 | h,초,중)

각 단계의 선택지는 19 / 21 / 28 개뿐이다. 음절 어휘의 1/60 수준이라
같은 문맥에서 통계가 훨씬 두껍게 쌓인다. 미본 문맥에서 음절 전체는 못 맞혀도
초성은 맞힐 수 있다 — 기존 모델에는 없던 부분 점수다.

저장도 같이 잡는다. 문맥당 최대 1,783개 카운트 대신 19+21+28=68개다.

대조군:
  음절직접 : 클로드_11 방식(음절을 통째로 예측). 같은 N, 같은 분할, 같은 표본.
  이걸 BPC로 이겨야 글림의 가역 분해가 출력축에서 일한 것이다.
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
씨앗 = 24401
공백 = "␣"
할인 = 0.75

가0, 초수, 중수, 종수 = 0xAC00, 19, 21, 28


def 분해(c: str):
    k = ord(c) - 가0 if len(c) == 1 else -1
    if not (0 <= k < 초수 * 중수 * 종수):
        return None
    return k // (종수 * 중수), (k // 종수) % 중수, k % 종수


def 조립(초, 중, 종):
    return chr(가0 + (초 * 중수 + 중) * 종수 + 종)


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


class 백오프:
    """문맥 -> 기호 카운트. 절대할인 보간."""

    def __init__(self, N, 기호수):
        self.N = N
        self.기호수 = 기호수
        self.표 = [collections.defaultdict(collections.Counter) for _ in range(N)]
        self.합 = [dict() for _ in range(N)]

    def 넣기(self, 문맥열, x):
        for o in range(self.N):
            if o > len(문맥열):
                break
            self.표[o][tuple(문맥열[len(문맥열) - o:]) if o else ()][x] += 1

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
            return max(표0.get(x, 0) - 할인, 0) / n + \
                할인 * len(표0) / n / self.기호수
        하위 = self.확률(h[1:], x)
        표o = self.표[o].get(h)
        if not 표o:
            return 하위
        n = self.합[o][h]
        return max(표o.get(x, 0) - 할인, 0) / n + 할인 * len(표o) / n * 하위


def 주(문장수: int, N: int, 방식: str):
    시작 = time.time()
    rng = random.Random(씨앗)
    문장들 = 코퍼스읽기(문장수)
    a1 = int(len(문장들) * 0.85)
    학습문, 시험문 = 문장들[:a1], 문장들[a1:]

    비한글 = collections.Counter()
    for s in 학습문:
        for c in s:
            if 분해(c) is None:
                비한글[c] += 1
    특수 = sorted(비한글)
    특수번호 = {c: i for i, c in enumerate(특수)}

    if 방식 == "자모연쇄":
        # 중성·종성 단계는 앞 단계 결과가 문맥에 붙으므로 차수가 1·2 더 필요하다
        초M = 백오프(N, 초수 + len(특수))
        중M = 백오프(4, 중수)
        종M = 백오프(4, 종수)
        # 계층마다 필요한 문맥 길이가 다르다.
        # 초성은 어휘를 정하므로 긴 문맥, 중성·종성은 음절 내부 음운 제약이
        # 지배하므로 짧은 문맥이면 충분하다. 길게 주면 오히려 희소해진다.
        중창, 종창 = 2, 1

        def 중문맥(h, 초):
            return list(h[-중창:]) + [f"§{초}"]

        def 종문맥(h, 초, 중):
            return list(h[-종창:]) + [f"§{초}", f"¶{중}"]

        for s in 학습문:
            for j, x in enumerate(s):
                h = s[max(0, j - N + 1):j]
                d = 분해(x)
                if d is None:
                    초M.넣기(h, 초수 + 특수번호[x])
                    continue
                초, 중, 종 = d
                초M.넣기(h, 초)
                중M.넣기(중문맥(h, 초), 중)
                종M.넣기(종문맥(h, 초, 중), 종)
        for m in (초M, 중M, 종M):
            m.굳히기()
        엔트리 = 초M.엔트리() + 중M.엔트리() + 종M.엔트리()

        def 확률(h, x):
            d = 분해(x)
            if d is None:
                return 초M.확률(h, 초수 + 특수번호.get(x, 0))
            초, 중, 종 = d
            p = 초M.확률(h, 초)
            p *= 중M.확률(tuple(중문맥(h, 초)), 중)
            p *= 종M.확률(tuple(종문맥(h, 초, 중)), 종)
            return p
    elif 방식 == "혼합":
        # 음절 표에 문맥이 있으면 음절직접, 미본이면 문자열 백오프 대신
        # **자모 연쇄로 백오프**한다. 미본 문맥에서 음절 전체는 못 맞혀도
        # 초·중·종은 각각 19/21/28 선택지라 통계가 남아 있다.
        어휘목록 = sorted({c for s in 학습문 for c in s})
        음M = 백오프(N, len(어휘목록))
        초M = 백오프(N, 초수 + len(특수))
        중M = 백오프(4, 중수)
        종M = 백오프(4, 종수)
        중창, 종창 = 2, 1

        def 중문맥(h, 초):
            return list(h[-중창:]) + [f"§{초}"]

        def 종문맥(h, 초, 중):
            return list(h[-종창:]) + [f"§{초}", f"¶{중}"]

        for s in 학습문:
            for j, x in enumerate(s):
                h = s[max(0, j - N + 1):j]
                음M.넣기(h, x)
                d = 분해(x)
                if d is None:
                    초M.넣기(h, 초수 + 특수번호[x])
                    continue
                초, 중, 종 = d
                초M.넣기(h, 초)
                중M.넣기(중문맥(h, 초), 중)
                종M.넣기(종문맥(h, 초, 중), 종)
        for m in (음M, 초M, 중M, 종M):
            m.굳히기()
        엔트리 = sum(m.엔트리() for m in (음M, 초M, 중M, 종M))

        def 자모확률(h, x):
            d = 분해(x)
            if d is None:
                return 초M.확률(h, 초수 + 특수번호.get(x, 0))
            초, 중, 종 = d
            return (초M.확률(h, 초)
                    * 중M.확률(tuple(중문맥(h, 초)), 중)
                    * 종M.확률(tuple(종문맥(h, 초, 중)), 종))

        def 확률(h, x):
            o = len(h)
            if o == 0:
                return 음M.확률(h, x)
            표o = 음M.표[o].get(h)
            if not 표o:
                # 미본 문맥: 문자열을 자르지 않고 자모 연쇄로 메운다
                return 자모확률(h, x)
            n = 음M.합[o][h]
            하위 = 확률(h[1:], x)
            return max(표o.get(x, 0) - 할인, 0) / n + 할인 * len(표o) / n * 하위
    else:
        어휘목록 = sorted({c for s in 학습문 for c in s})
        음M = 백오프(N, len(어휘목록))
        for s in 학습문:
            for j, x in enumerate(s):
                음M.넣기(s[max(0, j - N + 1):j], x)
        음M.굳히기()
        엔트리 = 음M.엔트리()

        def 확률(h, x):
            return 음M.확률(h, x)

    학습초 = time.time() - 시작
    어휘 = sorted({c for s in 학습문 for c in s})
    V = len(어휘)

    표본 = []
    for s in 시험문:
        for j in range(len(s)):
            표본.append((tuple(s[max(0, j - N + 1):j]), s[j]))
    rng.shuffle(표본)
    표본 = 표본[:2000]

    t0 = time.time()
    비트 = 0.0
    n = top1 = top10 = 0
    for h, x in 표본:
        비트 += -math.log2(max(확률(h, x), 1e-12))
        점 = {w: 확률(h, w) for w in 어휘}
        전순 = sorted(점.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        top1 += int(전순[0][0] == x)
        top10 += int(any(w == x for w, _ in 전순))
        n += 1
    추론초 = time.time() - t0

    return {
        "문장": len(문장들), "음절어휘": V, "N": N, "방식": 방식,
        "표엔트리": 엔트리, "학습초": round(학습초, 1),
        "추론_질의당ms": round(1000 * 추론초 / max(1, n), 2),
        "표본": n,
        "BPC": round(비트 / max(1, n), 4),
        "top1%": round(100 * top1 / max(1, n), 2),
        "top10%": round(100 * top10 / max(1, n), 2),
        "코드SHA256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()).hexdigest().upper(),
    }


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    방식 = sys.argv[3] if len(sys.argv) > 3 else "자모연쇄"
    보고 = 주(문장수, N, 방식)
    (뿌리 / f"glim3_claude13_{문장수}_N{N}_{방식}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['음절어휘']} N={N} 방식={방식} "
          f"엔트리 {보고['표엔트리']:,} 추론 {보고['추론_질의당ms']}ms")
    print(f"  BPC {보고['BPC']}  top1 {보고['top1%']}%  top10 {보고['top10%']}%")
