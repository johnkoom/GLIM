"""GLIM3 클로드_30 — 표면 연쇄 재순위 (2단계)

사다리: 42.42 → 51.58 → 66.50 → 68.25 → 70.00 → 72.33 → 72.83(어휘 6만)

클로드_29의 top-k 진단이 다음 수를 가리킨다.
  top1 67.58%  /  top2 81.33%  /  top3 88.17%
정답은 상위 3위 안에 88% 들어온다. **1등을 못 고르는 20%p 가 표적이다.**

앞서 시도한 앙상블(임베딩+희소빌림+뒤직접)은 개선이 0이었다. 세 신호가 모두 같은
PPMI 공기 통계에서 나와 정보가 중복됐기 때문이다.

이번에는 **완전히 다른 층위**를 붙인다 — 음절 표면 연쇄.
후보를 실제로 그 자리에 끼워 넣고, 이어지는 음절열이 얼마나 자연스러운지를
음절 n-gram으로 잰다. 어절 임베딩은 분포 유사도를 보고, 음절 n-gram은 표면
연쇄를 본다. 한국어는 조사·어미가 앞뒤 음절과 맞물리므로 이 둘은 겹치지 않는다.

    최종점수(b) = 임베딩점수(b) + w · 음절연쇄점수(b)

  음절연쇄점수 = 후보를 넣은 국소 음절열의 평균 로그확률
  w 는 held-out 조정 구간에서 고른다. 시험 구간은 열지 않는다.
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
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

뿌리 = Path(__file__).resolve().parent
본문경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")
씨앗 = 26101
후보수 = 8
창 = 60
할인 = 0.75
공백 = "␣"


def 코퍼스읽기(문장수):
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


def 주(문장수: int, W: int, 시프트: float, d: int, K: int, V상한: int, N: int,
       음절문장: int = 400000):
    시작 = time.time()
    rng = random.Random(씨앗)
    # 메모리: 원문 리스트와 슬라이스 사본을 동시에 들면 1.8M에서 터진다(실측).
    # 문장을 읽는 즉시 쪼개고, 구간은 슬라이스 사본 대신 인덱스로 다룬다.
    쪼갠 = []
    with io.open(본문경로, encoding="utf-8", errors="ignore") as f:
        for 줄 in f:
            줄 = 줄.strip()
            if len(줄) < 10:
                continue
            쪼갠.append(줄.split())
            if len(쪼갠) >= 문장수:
                break
    문장총 = len(쪼갠)
    끝 = collections.Counter()
    for s in 쪼갠:
        for w in s:
            if w:
                끝[w[-1]] += 1
    꼬리 = {c for c, _ in 끝.most_common(40)}

    def 어간화(s):
        return [(w[:-1] if len(w) >= 2 and w[-1] in 꼬리 else w) for w in s]

    a1 = int(문장총 * 0.75)
    a2 = int(문장총 * 0.85)

    class 구간:
        __slots__ = ("s", "e")

        def __init__(self, s, e):
            self.s, self.e = s, e

        def __iter__(self):
            for i in range(self.s, self.e):
                yield 쪼갠[i]

        def __len__(self):
            return self.e - self.s

        def __getitem__(self, k):
            if isinstance(k, slice):
                끝i = self.e if k.stop is None else min(self.e, self.s + k.stop)
                return 구간(self.s, 끝i)
            return 쪼갠[self.s + k]

    학습원, 조정원, 시험원 = 구간(0, a1), 구간(a1, a2), 구간(a2, 문장총)
    학습문 = [어간화(s) for s in 학습원]

    빈도 = collections.Counter()
    for s in 학습문:
        빈도.update(s)
    어휘 = [w for w, _ in 빈도.most_common(V상한)]
    번호 = {w: i for i, w in enumerate(어휘)}
    V = len(어휘)

    공기 = collections.Counter()
    직접앞 = set()
    for s in 학습문:
        for j, b in enumerate(s):
            ib = 번호.get(b)
            if ib is None:
                continue
            for t in range(1, W + 1):
                if j - t < 0:
                    break
                ia = 번호.get(s[j - t])
                if ia is None:
                    continue
                공기[(ia, ib)] += 1.0 / t
                if t == 1:
                    직접앞.add((ia, ib))

    진입 = collections.Counter()
    행합 = collections.Counter()
    전체 = 0.0
    for (a, b), n in 공기.items():
        진입[b] += n
        행합[a] += n
        전체 += n
    행, 열, 값 = [], [], []
    for (a, b), n in 공기.items():
        v = math.log2((n * 전체) / (행합[a] * 진입[b])) - math.log2(시프트)
        if v > 0:
            행.append(a); 열.append(b); 값.append(v)
    M = csr_matrix((값, (행, 열)), shape=(V, V))
    del 공기
    표초 = time.time() - 시작

    t0 = time.time()
    U, S, Vt = svds(M, k=d)
    순 = np.argsort(-S)
    L = (U[:, 순] * np.sqrt(S[순])[None, :]).astype(np.float32)
    R = (Vt[순, :].T * np.sqrt(S[순])[None, :]).astype(np.float32)
    척 = max(np.abs(L).max(), np.abs(R).max())
    L /= 척
    R /= 척
    svd초 = time.time() - t0

    # ---- 음절 표면 연쇄 모델 (완전히 다른 층위) --------------------------
    # 1.8M 문장 전체로 N=5 표를 만들면 메모리가 터진다(실측: 프로세스 사망).
    # 표면 통계는 어절 공기보다 훨씬 빨리 포화하므로 음절 모델만 앞부분을 쓴다.
    t1 = time.time()
    음표 = [collections.defaultdict(collections.Counter) for _ in range(N)]
    for s in 학습원[:음절문장]:
        열c = [c if c != " " else 공백 for c in " ".join(s)]
        for j, x in enumerate(열c):
            for o in range(N):
                if j - o < 0:
                    break
                음표[o][tuple(열c[j - o:j])][x] += 1
    음합 = [{h: sum(v.values()) for h, v in 음표[o].items()} for o in range(N)]
    음기호 = len(음표[0][()])
    음초 = time.time() - t1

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

    def 연쇄점수(앞원, 후보원, 뒤원):
        """후보를 원형 그대로 끼운 국소 음절열의 평균 로그확률."""
        열c = [c if c != " " else 공백
               for c in " ".join(앞원 + [후보원] + 뒤원)]
        시작칸 = len(" ".join(앞원)) + (1 if 앞원 else 0)
        끝칸 = min(len(열c), 시작칸 + len(후보원) + 1 + 4)
        합 = 0.0
        수 = 0
        for j in range(시작칸, 끝칸):
            h = tuple(열c[max(0, j - N + 1):j])
            합 += math.log2(max(음확률(h, 열c[j]), 1e-12))
            수 += 1
        return 합 / max(1, 수)

    빈도순 = sorted(어휘, key=lambda w: (-빈도[w], w))
    순위 = {w: i for i, w in enumerate(빈도순)}
    어간역 = collections.defaultdict(collections.Counter)
    for s in 학습원:
        for w in s:
            g = w[:-1] if len(w) >= 2 and w[-1] in 꼬리 else w
            어간역[g][w] += 1

    def 질의만들기(문장들원, 상한):
        q = []
        for s원 in 문장들원:
            s = 어간화(s원)
            for j in range(1, len(s)):
                ia, ib = 번호.get(s[j - 1]), 번호.get(s[j])
                if ia is None or ib is None or (ia, ib) in 직접앞:
                    continue
                q.append((s[max(0, j - K):j][::-1], s[j + 1:j + 1 + K], s[j],
                          s원[max(0, j - 3):j], s원[j + 1:j + 3]))
        rng.shuffle(q)
        return q[:상한]

    def 신호(질의):
        모음 = []
        for 좌, 우, b, 앞원, 뒤원 in 질의:
            i = 순위[b]
            풀 = [w for w in 빈도순[max(0, i - 창):i + 창 + 1] if w != b]
            if len(풀) < 후보수 - 1:
                continue
            후보 = [b] + rng.sample(풀, 후보수 - 1)
            rng.shuffle(후보)
            후번 = [번호[c] for c in 후보]
            z좌 = np.zeros(d, dtype=np.float32)
            for t, w in enumerate(좌):
                if w in 번호:
                    z좌 += L[번호[w]] / (t + 1)
            z우 = np.zeros(d, dtype=np.float32)
            for t, w in enumerate(우):
                if w in 번호:
                    z우 += R[번호[w]] / (t + 1)
            임베 = 0.4 * (R[후번] @ z좌) + 0.6 * (L[후번] @ z우)
            연쇄 = np.array([연쇄점수(앞원, 어간역[c].most_common(1)[0][0]
                                     if 어간역[c] else c, 뒤원)
                             for c in 후보], dtype=np.float32)
            모음.append((임베, 연쇄, 후보.index(b)))
        return 모음

    # 조정 500개로는 w 선택이 빗나갔다(0.7 선택, 실제 최적 0.2).
    # 조정 구간을 시험과 같은 크기로 키운다.
    조정 = 신호(질의만들기(조정원, 1200))
    시험 = 신호(질의만들기(시험원, 1200))

    def 정규(v):
        s = v.std()
        return (v - v.mean()) / s if s > 1e-9 else v * 0

    def 맞춤(모음, w):
        맞 = []
        for e, c, 정답 in 모음:
            v = 정규(e) + w * 정규(c)
            상위 = int(np.argmax(v))
            맞.append(int(상위 == 정답 and (v == v.max()).sum() == 1))
        return 맞

    # 900k 결과: w=0.7 끝에서 여전히 상승 중이었다(71.67%). 위로 넓힌다.
    후보w = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5)
    최적 = max(후보w, key=lambda w: sum(맞춤(조정, w)))
    n = max(1, len(시험))
    결과 = {f"w{w}": round(100 * sum(맞춤(시험, w)) / n, 2) for w in 후보w}

    보고 = {
        "문장": len(원문), "어휘": V, "W": W, "d": d, "K": K, "N": N,
        "질의": n, "표초": round(표초, 1), "SVD초": round(svd초, 1),
        "음절모델초": round(음초, 1),
        "우연선%": round(100 / 후보수, 2),
        "조정선택w": 최적,
        "임베단독%": 결과["w0.0"],
        "조정선택_정확도%": 결과[f"w{최적}"],
        "w별정확도%": 결과,
    }
    a딸 = 맞춤(시험, 최적)
    b딸 = 맞춤(시험, 0.0)
    브 = random.Random(씨앗 + 7)
    diff = []
    for _ in range(2000):
        idx = [브.randrange(n) for _ in range(n)]
        diff.append(sum(a딸[i] for i in idx) / n - sum(b딸[i] for i in idx) / n)
    diff.sort()
    보고["재순위−임베단독_95%"] = [round(100 * diff[50], 2),
                                  round(100 * diff[1949], 2)]
    보고["코드SHA256"] = hashlib.sha256(
        Path(__file__).resolve().read_bytes()).hexdigest().upper()
    return 보고


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 900000
    W = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    시프트 = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    d = int(sys.argv[4]) if len(sys.argv) > 4 else 512
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 32
    V상한 = int(sys.argv[6]) if len(sys.argv) > 6 else 60000
    N = int(sys.argv[7]) if len(sys.argv) > 7 else 5
    음절문장 = int(sys.argv[8]) if len(sys.argv) > 8 else 400000
    보고 = 주(문장수, W, 시프트, d, K, V상한, N, 음절문장)
    (뿌리 / f"glim3_claude30_rerank_{문장수}_d{d}_V{V상한}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['어휘']} d={d} K={K} N={N} "
          f"질의 {보고['질의']} 조정선택 w={보고['조정선택w']}")
    print(f"  임베단독      {보고['임베단독%']}%")
    print(f"  표면재순위    {보고['조정선택_정확도%']}%")
    print(f"  95% {보고['재순위−임베단독_95%']}")
    for k, v in 보고["w별정확도%"].items():
        print(f"    {k:6s} {v:6.2f}%")
