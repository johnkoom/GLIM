"""GLIM3 클로드_21 — 의미 학습기의 저장-성능 곡선

클로드_20이 확인한 것 (60k):
  실수 SVD 30.47%  >  희소 PPMI 빌림 29.27%  >  이진화 24.13%  >  무작위이진 10.27%
  **저차원 분해 자체는 학습으로 작동한다.** 희소 프로필을 통째로 들고 있는
  기억형보다 낫다. 잃은 것은 부호 이진화(-6.3%p)이고 ITQ 회전으로도 못 메웠다.

그렇다면 물어야 할 것은 '이진이냐 실수냐'가 아니라 **같은 저장 예산에서 무엇이
가장 정확한가**이다. 학습축의 정의가 그것이기 때문이다 —
데이터가 늘어도 커지지 않는 고정 크기 표현으로 얼마나 잘하는가.

이 판은 한 번의 SVD에서 여러 (차원 d, 양자화 q) 조합을 만들어
**저장 바이트 대 정확도 곡선**을 그린다. 희소 PPMI(기억형)를 같은 그림에 놓아
어느 예산부터 학습형이 기억형을 이기는지 찾는다.

  q = float32 / int8 / 이진(부호)
  저장 = 2 · V · d · (바이트/차원)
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
씨앗 = 25201
어휘상한 = 30000
후보수 = 8
이웃수 = 32
창 = 60
# 60k 결과: d가 작을수록 좋았다(float32 d64 35.08% > d128 31.33% > d384 29.00%).
# 고차원 성분은 노이즈다. 더 낮은 쪽으로 범위를 넓힌다.
최대d = 256
차원표 = (8, 16, 24, 32, 48, 64, 128, 256)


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


def 꼬리사전(문장들, 상위=40):
    끝 = collections.Counter()
    for s in 문장들:
        for w in s:
            if w:
                끝[w[-1]] += 1
    return {c for c, _ in 끝.most_common(상위)}


def 주(문장수: int):
    시작 = time.time()
    rng = random.Random(씨앗)
    원 = 코퍼스읽기(문장수)
    꼬리 = 꼬리사전(원)
    문장들 = [[(w[:-1] if len(w) >= 2 and w[-1] in 꼬리 else w) for w in s]
              for s in 원]
    a1 = int(len(문장들) * 0.8)
    학습문, 시험문 = 문장들[:a1], 문장들[a1:]

    빈도 = collections.Counter()
    for s in 학습문:
        빈도.update(s)
    어휘 = [w for w, _ in 빈도.most_common(어휘상한)]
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

    행, 열, 값 = [], [], []
    프로 = {}
    항목수 = 0
    for a, 이웃 in C.items():
        dd = {}
        for b, n in 이웃.items():
            v = math.log2(n * 전체 / (행합[a] * 진입[b]))
            if v > 0:
                dd[b] = v
                행.append(번호[a]); 열.append(번호[b]); 값.append(v)
        if dd:
            프로[a] = dd
            항목수 += len(dd)
    M = csr_matrix((값, (행, 열)), shape=(V, V))
    표초 = time.time() - 시작

    t0 = time.time()
    U, S, Vt = svds(M, k=최대d)
    순 = np.argsort(-S)
    U, S, Vt = U[:, 순], S[순], Vt[순, :]
    L전 = U * np.sqrt(S)[None, :]
    R전 = (Vt.T) * np.sqrt(S)[None, :]
    svd초 = time.time() - t0

    역색인 = collections.defaultdict(list)
    for a, dd in 프로.items():
        for b in dd:
            역색인[b].append(a)

    def 희소빌림(a, 후보):
        점 = collections.Counter()
        for b, va in 프로.get(a, {}).items():
            열2 = 역색인[b]
            if len(열2) > 3000:
                continue
            for a2 in 열2:
                if a2 != a:
                    점[a2] += va * 프로[a2][b]
        s = collections.Counter()
        for a2, _ in 점.most_common(이웃수):
            for t, v in 프로[a2].items():
                s[t] += v
        return {c: s[c] for c in 후보}

    빈도순 = sorted(어휘, key=lambda w: (-빈도[w], w))
    순위 = {w: i for i, w in enumerate(빈도순)}
    본쌍 = {(a, b) for a in C for b in C[a]}
    질의 = []
    for s in 시험문:
        for a, b in zip(s, s[1:]):
            if a in 번호 and b in 번호 and (a, b) not in 본쌍 and a in 프로:
                질의.append((a, b))
    rng.shuffle(질의)
    질의 = 질의[:1200]

    # 표현 만들기: (이름, L, R, 바이트)
    표현 = {}
    for d in 차원표:
        Ld, Rd = L전[:, :d], R전[:, :d]
        표현[f"float32_d{d}"] = (Ld, Rd, 2 * V * d * 4)
        s = max(np.abs(Ld).max(), np.abs(Rd).max())
        표현[f"int8_d{d}"] = (np.round(Ld / s * 127), np.round(Rd / s * 127),
                             2 * V * d)
        표현[f"binary_d{d}"] = (np.where(Ld > 0, 1.0, -1.0),
                                np.where(Rd > 0, 1.0, -1.0), 2 * V * d // 8)

    이름들 = list(표현) + ["희소PPMI빌림", "진입차수", "빈도"]
    미시 = {k: [] for k in 이름들}
    실행 = 0
    for a, b in 질의:
        i = 순위[b]
        풀 = [w for w in 빈도순[max(0, i - 창):i + 창 + 1] if w != b]
        if len(풀) < 후보수 - 1:
            continue
        후보 = [b] + rng.sample(풀, 후보수 - 1)
        rng.shuffle(후보)
        실행 += 1
        ia = 번호[a]
        후보번 = [번호[c] for c in 후보]
        점수 = {}
        for k, (Ld, Rd, _) in 표현.items():
            v = Ld[ia] @ Rd[후보번].T
            점수[k] = {c: float(v[j]) for j, c in enumerate(후보)}
        점수["희소PPMI빌림"] = 희소빌림(a, 후보)
        점수["진입차수"] = {c: 진입[c] for c in 후보}
        점수["빈도"] = {c: 빈도[c] for c in 후보}
        for k in 이름들:
            v = 점수[k]
            최고 = max(v.values())
            선두 = [c for c, x in v.items() if x == 최고]
            미시[k].append(int(len(선두) == 1 and 선두[0] == b))

    n = max(1, 실행)
    희소바이트 = 항목수 * 8
    결과 = {}
    for k in 이름들:
        바이트 = 표현[k][2] if k in 표현 else (희소바이트 if k == "희소PPMI빌림" else 0)
        결과[k] = {"정확도%": round(100 * sum(미시[k]) / n, 2),
                   "저장바이트": int(바이트)}

    # 주력(같은 저장 예산에서 최고인 저차원 표현) 대 기억형(희소 PPMI) 짝부트스트랩
    주력 = max((k for k in 표현), key=lambda k: sum(미시[k]))
    브 = random.Random(씨앗 + 7)
    차이 = {k: [] for k in ("희소PPMI빌림", "진입차수", "빈도")}
    for _ in range(2000):
        idx = [브.randrange(n) for _ in range(n)]
        기준 = sum(미시[주력][i] for i in idx) / n
        for k in 차이:
            차이[k].append(기준 - sum(미시[k][i] for i in idx) / n)

    def 구간(v):
        v = sorted(v)
        return [round(100 * v[int(0.025 * len(v))], 2),
                round(100 * v[int(0.975 * len(v))], 2)]

    return {
        "문장": len(문장들), "어휘": V, "질의": 실행,
        "PPMI항목": 항목수, "희소바이트": int(희소바이트),
        "표초": round(표초, 1), "SVD초": round(svd초, 1),
        "우연선%": round(100 / 후보수, 2),
        "주력": 주력,
        "짝부트95%": {k: 구간(v) for k, v in 차이.items()},
        "결과": 결과,
        "코드SHA256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()).hexdigest().upper(),
    }


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    보고 = 주(문장수)
    (뿌리 / f"glim3_claude21_sweep_{문장수}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['어휘']} 질의 {보고['질의']} "
          f"희소 {보고['희소바이트']:,}B / SVD {보고['SVD초']}초")
    항 = sorted(보고["결과"].items(), key=lambda kv: -kv[1]["정확도%"])
    print(f"{'표현':16s} {'정확도':>8s} {'저장':>12s}")
    for k, v in 항:
        print(f"{k:16s} {v['정확도%']:7.2f}% {v['저장바이트']:12,}B")
