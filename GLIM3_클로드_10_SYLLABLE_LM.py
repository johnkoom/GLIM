"""GLIM3 클로드_10 — 음절 단위 확률 언어모델

클로드_09 부검:
  BPC 3.7389가 나왔지만 어절 단위였다. 어휘 3만 밖 정답은 평가에서 빠지므로
  101의 BPC 3.58과 같은 축이 아니다. 비교가 불가능한 숫자였다.

음절 단위로 내리면 셋이 동시에 해결된다.
  - 어휘가 수천 개로 작아져 미등록이 거의 없다 -> BPC가 전 구간을 덮는다.
  - 한글 음절 1개 = 문자 1개이므로 BPC 정의가 101과 정확히 같아진다.
  - 글몸이 애초에 음절 단위다 -> 글림 좌표가 자연스럽게 맞물린다.

구조는 09와 같다. 거리별 분리 장 + held-out EM 혼합 + 빌림 백오프.
글림 자리: 미본 음절 문맥을 글몸 58비트 최근접 음절로 메운다.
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
씨앗 = 24101
이웃수 = 16
공백 = "␣"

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


def 음절열(문장: str):
    return [c if c != " " else 공백 for c in 문장]


def 코퍼스읽기(문장수: int):
    문장들 = []
    with io.open(본문경로, encoding="utf-8", errors="ignore") as f:
        for 줄 in f:
            줄 = 줄.strip()
            if len(줄) < 10:
                continue
            문장들.append(음절열(줄))
            if len(문장들) >= 문장수:
                break
    return 문장들


def 주(문장수: int, K: int, 빌림켬: bool = True):
    시작 = time.time()
    rng = random.Random(씨앗)
    문장들 = 코퍼스읽기(문장수)
    a1 = int(len(문장들) * 0.7)
    a2 = int(len(문장들) * 0.85)
    학습문, 조정문, 시험문 = 문장들[:a1], 문장들[a1:a2], 문장들[a2:]

    빈도 = collections.Counter()
    for s in 학습문:
        빈도.update(s)
    어휘 = sorted(빈도)
    번호 = {w: i for i, w in enumerate(어휘)}
    V = len(어휘)
    총 = sum(빈도.values())
    P_uni = {w: 빈도[w] / 총 for w in 어휘}

    C = [collections.defaultdict(collections.Counter) for _ in range(K)]
    행합 = [collections.Counter() for _ in range(K)]
    for s in 학습문:
        for j, b in enumerate(s):
            if b not in 번호:
                continue
            for d in range(1, K + 1):
                i = j - d
                if i < 0:
                    break
                a = s[i]
                if a in 번호:
                    C[d - 1][a][b] += 1
                    행합[d - 1][a] += 1
    학습초 = time.time() - 시작

    한글어휘 = [w for w in 어휘 if 음절비트(w) is not None]
    글몸행렬 = np.zeros((len(한글어휘), 58), dtype=np.uint8)
    for i, w in enumerate(한글어휘):
        글몸행렬[i] = 음절비트(w)
    있음 = np.array([w in C[0] for w in 한글어휘])

    역색인 = collections.defaultdict(list)
    for a, dd in C[0].items():
        for b in dd:
            역색인[b].append(a)

    _이웃캐시: dict[str, list] = {}

    def 이웃찾기(a):
        if a in _이웃캐시:
            return _이웃캐시[a]
        결 = []
        if a in C[0]:
            점 = collections.Counter()
            for b in C[0][a]:
                열 = 역색인[b]
                if len(열) > 800:
                    continue
                for a2 in 열:
                    if a2 != a:
                        점[a2] += 1
            결 = [w for w, _ in 점.most_common(이웃수)]
        else:
            v = 음절비트(a)
            if v is not None and 있음.any():
                d = (글몸행렬 != v).sum(axis=1)
                d = np.where(있음, d, 10 ** 6)
                k = min(이웃수, int(있음.sum()))
                결 = [한글어휘[i] for i in np.argpartition(d, k - 1)[:k]]
        _이웃캐시[a] = 결
        return 결

    def 조건부(d, a):
        표 = C[d].get(a)
        if 표:
            n = 행합[d][a]
            return {b: c / n for b, c in 표.items()}
        if not 빌림켬:
            return None
        이웃 = 이웃찾기(a)
        if not 이웃:
            return None
        합 = collections.Counter()
        t = 0
        for a2 in 이웃:
            표2 = C[d].get(a2)
            if 표2:
                합.update(표2)
                t += 행합[d][a2]
        return None if t == 0 else {b: c / t for b, c in 합.items()}

    def 표본(문장들_, 상한):
        표 = []
        for s in 문장들_:
            for j in range(1, len(s)):
                if s[j] in 번호:
                    표.append(([s[j - 1 - d] for d in range(min(K, j))], s[j]))
        rng.shuffle(표)
        return 표[:상한]

    조정표 = 표본(조정문, 4000)
    시험표 = 표본(시험문, 4000)

    λ = np.full(K + 1, 1.0 / (K + 1))
    for _ in range(15):
        분자 = np.zeros(K + 1)
        for 문맥, 정답 in 조정표:
            성분 = [λ[0] * P_uni.get(정답, 1e-12)]
            for d, a in enumerate(문맥[:K]):
                dist = 조건부(d, a)
                성분.append(λ[d + 1] * (dist.get(정답, 0.0) if dist else 0.0))
            while len(성분) < K + 1:
                성분.append(0.0)
            t = sum(성분)
            if t <= 0:
                continue
            for i in range(K + 1):
                분자[i] += 성분[i] / t
        if 분자.sum() > 0:
            λ = 분자 / 분자.sum()

    def 평가(표, λ사용):
        비트 = 0.0
        n = top1 = top10 = 0
        for 문맥, 정답 in 표:
            점 = {w: λ사용[0] * p for w, p in P_uni.items()}
            for d, a in enumerate(문맥[:K]):
                dist = 조건부(d, a)
                if dist:
                    for b, v in dist.items():
                        점[b] = 점.get(b, 0.0) + λ사용[d + 1] * v
            t = sum(점.values())
            p = max(점.get(정답, 0.0) / t, 1e-12) if t > 0 else 1e-12
            비트 += -math.log2(p)
            전순 = sorted(점.items(), key=lambda x: (-x[1], x[0]))[:10]
            top1 += int(전순 and 전순[0][0] == 정답)
            top10 += int(any(w == 정답 for w, _ in 전순))
            n += 1
        return {"BPC": round(비트 / max(1, n), 4),
                "top1%": round(100 * top1 / max(1, n), 2),
                "top10%": round(100 * top10 / max(1, n), 2), "n": n}

    t0 = time.time()
    주결과 = 평가(시험표, λ)
    추론초 = time.time() - t0
    유니 = 평가(시험표, np.array([1.0] + [0.0] * K))

    미본문맥 = sum(1 for 문맥, _ in 시험표 if 문맥 and 문맥[0] not in C[0])
    보고 = {
        "문장": len(문장들), "음절어휘": V, "K": K, "빌림": 빌림켬,
        "학습파라미터수": K + 1, "λ": [round(float(x), 4) for x in λ],
        "학습초": round(학습초, 1),
        "추론_질의당ms": round(1000 * 추론초 / max(1, 주결과["n"]), 2),
        "미본직전문맥": 미본문맥,
        "주력": 주결과, "유니그램기준선": 유니,
        "코드SHA256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()).hexdigest().upper(),
    }
    return 보고


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    빌림 = (sys.argv[3] != "0") if len(sys.argv) > 3 else True
    보고 = 주(문장수, K, 빌림)
    (뿌리 / f"glim3_claude10_syl_{문장수}_K{K}_{'loan' if 빌림 else 'noloan'}.json"
     ).write_text(json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    m, u = 보고["주력"], 보고["유니그램기준선"]
    print(f"문장 {보고['문장']} 음절어휘 {보고['음절어휘']} K={K} 빌림={빌림} "
          f"λ={보고['λ']}")
    print(f"  주력      BPC {m['BPC']}  top1 {m['top1%']}%  top10 {m['top10%']}%  (n={m['n']})")
    print(f"  유니그램  BPC {u['BPC']}  top1 {u['top1%']}%  top10 {u['top10%']}%")
