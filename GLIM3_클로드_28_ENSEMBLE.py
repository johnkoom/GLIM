"""GLIM3 클로드_28 — 신호 앙상블

사다리 (400k, 8지선다, 미본 쌍, 빈도순위 인접 오답, 우연선 12.5%):
  42.42%  클로드_21  왼쪽 1낱말 / 창1 / d128
  51.58%  클로드_25  창5 SPPMI / 문맥 K16~48 / d256
  66.50%  클로드_26  + 양방향 β=0.4 / d256
  68.08%  클로드_26  + d512
  59.92%  클로드_27  거리별 분리차선 — 뭉친장(64.67%)보다 낮아 기각

남은 것은 서로 다른 오류를 내는 신호를 합치는 것이다. 지금 주력(저차원 양방향)이
놓치는 것을 다른 두 신호가 잡는지 본다.

  신호1 양방향임베딩 : 저차원 SVD. 분포 일반화가 강하다.
  신호2 희소PPMI빌림  : 프로필이 닮은 낱말의 실제 연결을 빌린다(클로드_235).
                        압축을 안 해서 국소적으로 정확하다.
  신호3 오른쪽직접    : 정답 뒤 낱말과의 학습 직접 카운트. 미본 조건은 '앞 낱말과의
                        쌍'에만 걸려 있으므로 뒤쪽 직접 카운트는 합법적으로 쓸 수 있다.

각 신호를 후보 안에서 순위로 바꾼 뒤(스케일이 다르므로) 가중 합한다.
가중치는 held-out 조정 구간에서 격자 탐색으로 고른다 — 시험 구간은 열지 않는다.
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
씨앗 = 25901
어휘상한 = 30000
후보수 = 8
창 = 60
이웃수 = 32


def 코퍼스읽기(문장수):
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


def 순위점(v):
    """후보 안에서 순위로 바꾼다(0..1). 스케일이 다른 신호를 합치기 위함."""
    a = np.asarray(v, dtype=np.float64)
    순 = a.argsort().argsort().astype(np.float64)
    return 순 / max(1, len(a) - 1)


def 주(문장수: int, W: int, 시프트: float, d: int, K: int):
    시작 = time.time()
    rng = random.Random(씨앗)
    원 = 코퍼스읽기(문장수)
    끝 = collections.Counter()
    for s in 원:
        for w in s:
            if w:
                끝[w[-1]] += 1
    꼬리 = {c for c, _ in 끝.most_common(40)}
    문장들 = [[(w[:-1] if len(w) >= 2 and w[-1] in 꼬리 else w) for w in s]
              for s in 원]
    a1 = int(len(문장들) * 0.75)
    a2 = int(len(문장들) * 0.85)
    학습문, 조정문, 시험문 = 문장들[:a1], 문장들[a1:a2], 문장들[a2:]

    빈도 = collections.Counter()
    for s in 학습문:
        빈도.update(s)
    어휘 = [w for w, _ in 빈도.most_common(어휘상한)]
    번호 = {w: i for i, w in enumerate(어휘)}
    V = len(어휘)

    공기 = collections.Counter()
    직접앞 = set()
    직접뒤 = collections.defaultdict(collections.Counter)   # b -> 다음낱말
    for s in 학습문:
        for j, b in enumerate(s):
            ib = 번호.get(b)
            if ib is None:
                continue
            if j + 1 < len(s) and s[j + 1] in 번호:
                직접뒤[ib][번호[s[j + 1]]] += 1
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

    프로 = collections.defaultdict(dict)
    for i2, (r, c) in enumerate(zip(행, 열)):
        프로[r][c] = 값[i2]
    역색인 = collections.defaultdict(list)
    for a, dd in 프로.items():
        for b in dd:
            역색인[b].append(a)

    def 희소빌림(ia, 후번):
        점 = collections.Counter()
        for b, va in 프로.get(ia, {}).items():
            열2 = 역색인[b]
            if len(열2) > 3000:
                continue
            for a2 in 열2:
                if a2 != ia:
                    점[a2] += va * 프로[a2][b]
        s = collections.Counter()
        for a2, _ in 점.most_common(이웃수):
            for t2, v2 in 프로[a2].items():
                s[t2] += v2
        return np.array([s.get(c, 0.0) for c in 후번])

    빈도순 = sorted(어휘, key=lambda w: (-빈도[w], w))
    순위 = {w: i for i, w in enumerate(빈도순)}

    def 질의만들기(문장들_, 상한):
        q = []
        for s in 문장들_:
            for j in range(1, len(s)):
                ia, ib = 번호.get(s[j - 1]), 번호.get(s[j])
                if ia is None or ib is None or (ia, ib) in 직접앞:
                    continue
                q.append((s[max(0, j - K):j][::-1], s[j + 1:j + 1 + K], s[j]))
        rng.shuffle(q)
        return q[:상한]

    조정질의 = 질의만들기(조정문, 700)
    시험질의 = 질의만들기(시험문, 1200)

    def 신호계산(질의):
        모음 = []
        for 좌, 우, b in 질의:
            i = 순위[b]
            풀 = [w for w in 빈도순[max(0, i - 창):i + 창 + 1] if w != b]
            if len(풀) < 후보수 - 1:
                continue
            후보 = [b] + rng.sample(풀, 후보수 - 1)
            rng.shuffle(후보)
            후번 = [번호[c] for c in 후보]
            정답칸 = 후보.index(b)

            z좌 = np.zeros(d, dtype=np.float32)
            for t, w in enumerate(좌):
                if w in 번호:
                    z좌 += L[번호[w]] / (t + 1)
            z우 = np.zeros(d, dtype=np.float32)
            for t, w in enumerate(우):
                if w in 번호:
                    z우 += R[번호[w]] / (t + 1)
            임베 = 0.4 * (R[후번] @ z좌) + 0.6 * (L[후번] @ z우)

            빌림 = 희소빌림(번호[좌[0]], 후번) if 좌 and 좌[0] in 번호 \
                else np.zeros(len(후번))

            뒤 = np.zeros(len(후번))
            if 우 and 우[0] in 번호:
                다음 = 번호[우[0]]
                for j2, c in enumerate(후번):
                    뒤[j2] = 직접뒤[c].get(다음, 0)

            모음.append((순위점(임베), 순위점(빌림), 순위점(뒤), 정답칸))
        return 모음

    조정 = 신호계산(조정질의)
    시험 = 신호계산(시험질의)

    def 점수(모음, w1, w2, w3):
        맞 = []
        for e, l, r, 정답 in 모음:
            v = w1 * e + w2 * l + w3 * r
            최고 = v.max()
            선두 = np.nonzero(v == 최고)[0]
            맞.append(int(len(선두) == 1 and 선두[0] == 정답))
        return 맞

    최적 = None
    for w2 in (0.0, 0.1, 0.2, 0.3, 0.5):
        for w3 in (0.0, 0.1, 0.2, 0.3, 0.5):
            정 = sum(점수(조정, 1.0, w2, w3))
            if 최적 is None or 정 > 최적[0]:
                최적 = (정, w2, w3)
    _, w2, w3 = 최적

    결과 = {
        "임베단독": 점수(시험, 1.0, 0.0, 0.0),
        "임베+빌림": 점수(시험, 1.0, w2, 0.0),
        "임베+뒤직접": 점수(시험, 1.0, 0.0, w3),
        "앙상블": 점수(시험, 1.0, w2, w3),
    }
    n = max(1, len(시험))
    보고 = {
        "문장": len(문장들), "어휘": V, "W": W, "d": d, "K": K,
        "조정선택_w2빌림": w2, "조정선택_w3뒤직접": w3,
        "질의": n, "표초": round(표초, 1), "SVD초": round(svd초, 1),
        "우연선%": round(100 / 후보수, 2),
        "정확도%": {k: round(100 * sum(v) / n, 2) for k, v in 결과.items()},
    }
    브 = random.Random(씨앗 + 7)
    diff = []
    for _ in range(2000):
        idx = [브.randrange(n) for _ in range(n)]
        diff.append(sum(결과["앙상블"][i] for i in idx) / n
                    - sum(결과["임베단독"][i] for i in idx) / n)
    diff.sort()
    보고["앙상블_임베단독대비95%"] = [round(100 * diff[50], 2),
                                     round(100 * diff[1949], 2)]
    보고["코드SHA256"] = hashlib.sha256(
        Path(__file__).resolve().read_bytes()).hexdigest().upper()
    return 보고


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    W = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    시프트 = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    d = int(sys.argv[4]) if len(sys.argv) > 4 else 512
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 32
    보고 = 주(문장수, W, 시프트, d, K)
    (뿌리 / f"glim3_claude28_ens_{문장수}_d{d}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} d={d} K={K} 질의 {보고['질의']} "
          f"조정선택 w2={보고['조정선택_w2빌림']} w3={보고['조정선택_w3뒤직접']}")
    for k, v in sorted(보고["정확도%"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:12s} {v:6.2f}%")
    print("앙상블−임베단독 95%:", 보고["앙상블_임베단독대비95%"])
