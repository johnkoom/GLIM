"""GLIM3 클로드_12 — 문맥 비트맵 백오프

클로드_11 부검:
  글몸 백오프를 '문맥의 마지막 음절을 형제 음절로 치환'으로 구현했고 세 방식
  모두 plain보다 나빴다. 그건 낱개 음절의 소리 닮음을 본 것이고, 소리가 비슷한
  음절은 문맥 분포가 다르다(교리 2).

클로드_12:
  **나열된 음절들의 비트맵 전체**를 좌표로 쓴다.
  문맥 h = (c1..co) 를 o×58 비트로 펴고, 본 적 있는 문맥들 중 비트 거리가
  가까운 것을 찾아 그 분포를 빌린다. 한 자리만 바꾸는 게 아니라 여러 자리가
  조금씩 다른 문맥까지 이웃으로 잡힌다.

  이것이 낱개 음절 치환과 다른 점: 치환은 '이 음절과 닮은 음절'을 묻지만
  비트맵 거리는 '이 문맥과 닮은 문맥'을 묻는다. 의미의 단위가 문맥이므로
  후자가 교리에 맞는 질문이다.

대조군:
  plain      : 글몸 없이 문자열 백오프만 (클로드_11 최고 성적)
  무작위이웃 : 같은 개수의 본 문맥을 무작위로 뽑아 빌림
  이 둘을 모두 이겨야 문맥 비트맵이 일한 것이다.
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
씨앗 = 24301
공백 = "␣"
할인 = 0.75
이웃수 = 8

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


영58 = np.zeros(58, dtype=np.uint8)


def 음절벡(c: str):
    v = 음절비트(c)
    return 영58 if v is None else v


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


def 주(문장수: int, N: int, 방식: str):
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
                표[o][tuple(s[j - o:j])][x] += 1
    행합 = [{h: sum(v.values()) for h, v in 표[o].items()} for o in range(N)]
    어휘 = sorted(표[0][()].keys())
    V = len(어휘)
    학습초 = time.time() - 시작

    # order 별 본 문맥의 비트맵 행렬
    문맥목록: list[list[tuple]] = [[] for _ in range(N)]
    비트맵: list[np.ndarray | None] = [None] * N
    for o in range(1, N):
        키 = list(표[o].keys())
        if not 키:
            continue
        문맥목록[o] = 키
        M = np.zeros((len(키), 58 * o), dtype=np.uint8)
        for i, h in enumerate(키):
            M[i] = np.concatenate([음절벡(c) for c in h])
        비트맵[o] = M
    비트맵초 = time.time() - 시작

    _빌림캐시: dict[tuple, dict | None] = {}

    def 비트맵빌림(h):
        """미본 문맥 h 와 비트 거리가 가까운 본 문맥들의 분포를 합친다."""
        if h in _빌림캐시:
            return _빌림캐시[h]
        o = len(h)
        M = 비트맵[o]
        결 = None
        if M is not None and len(문맥목록[o]) >= 이웃수:
            if 방식 == "비트맵":
                v = np.concatenate([음절벡(c) for c in h])
                d = (M != v).sum(axis=1)
                후 = np.argpartition(d, 이웃수 - 1)[:이웃수]
            else:                                   # 무작위이웃 대조군
                후 = rng.sample(range(len(문맥목록[o])), 이웃수)
            합 = collections.Counter()
            t = 0
            for i in 후:
                h2 = 문맥목록[o][i]
                합.update(표[o][h2])
                t += 행합[o][h2]
            if t > 0:
                결 = {"분포": 합, "합": t}
        _빌림캐시[h] = 결
        return 결

    유니 = 표[0][()]
    유니합 = 행합[0][()]

    def 확률(h, x):
        o = len(h)
        if o == 0:
            return max(유니.get(x, 0) - 할인, 0) / 유니합 + \
                   할인 * len(유니) / 유니합 / V
        하위 = 확률(h[1:], x)
        표o = 표[o].get(h)
        if 표o:
            n = 행합[o][h]
            return max(표o.get(x, 0) - 할인, 0) / n + 할인 * len(표o) / n * 하위
        if 방식 != "plain":
            b = 비트맵빌림(h)
            if b:
                t = b["합"]
                합 = b["분포"]
                return max(합.get(x, 0) - 할인, 0) / t + 할인 * len(합) / t * 하위
        return 하위

    표본 = []
    for s in 시험문:
        for j in range(len(s)):
            표본.append((tuple(s[max(0, j - N + 1):j]), s[j]))
    rng.shuffle(표본)
    표본 = 표본[:2000]

    t0 = time.time()
    비트 = 0.0
    n = top1 = top10 = 미본 = 0
    for h, x in 표본:
        if h and h not in 표[len(h)]:
            미본 += 1
        비트 += -math.log2(max(확률(h, x), 1e-12))
        점 = {w: 확률(h, w) for w in 어휘}
        전순 = sorted(점.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        top1 += int(전순[0][0] == x)
        top10 += int(any(w == x for w, _ in 전순))
        n += 1
    추론초 = time.time() - t0

    return {
        "문장": len(문장들), "음절어휘": V, "N": N, "방식": 방식,
        "학습초": round(학습초, 1), "비트맵초": round(비트맵초 - 학습초, 1),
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
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    방식 = sys.argv[3] if len(sys.argv) > 3 else "비트맵"
    보고 = 주(문장수, N, 방식)
    (뿌리 / f"glim3_claude12_{문장수}_N{N}_{방식}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['음절어휘']} N={N} 방식={방식} "
          f"미본 {보고['미본최장문맥']}/{보고['표본']} 추론 {보고['추론_질의당ms']}ms")
    print(f"  BPC {보고['BPC']}  top1 {보고['top1%']}%  top10 {보고['top10%']}%")
