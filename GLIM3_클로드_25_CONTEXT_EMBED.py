"""GLIM3 클로드_25 — 문맥 확장 + PPMI 변형

클로드_21/22의 주력(int8 d128, 42.42%)은 실마리를 **직전 1낱말**만 봤다.
클로드_08에서 문맥을 1→5로 넓혔을 때 top1이 1.58→2.50%로 올랐던 것을
이 표현에도 적용한다.

이 판에서 한 번에 스윕하는 것 셋:
  1) 문맥 폭 K — 앞 K낱말의 왼쪽 벡터를 거리 가중으로 합쳐 질의를 만든다
  2) 공기 창 W — PPMI 를 만들 때 몇 칸 앞까지 이웃으로 셀지
  3) PPMI 변형 — 원본 / CDS(문맥분포 평활 α=0.75) / SPPMI(shift k)
     둘 다 word2vec 계열에서 검증된 표준 개선이며 카운팅만으로 계산된다.

미본 조건은 그대로다 — 직전 낱말과 정답의 쌍이 학습에 0회인 질의만 쓴다.
오답도 그대로 빈도 순위 ±60 인접에서 뽑는다.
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
씨앗 = 25601
어휘상한 = 30000
후보수 = 8
창 = 60
d = 128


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


def 주(문장수: int, W: int, 변형: str, 시프트: float, K최대: int, d: int = 128):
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
    a1 = int(len(문장들) * 0.8)
    학습문, 시험문 = 문장들[:a1], 문장들[a1:]

    빈도 = collections.Counter()
    for s in 학습문:
        빈도.update(s)
    어휘 = [w for w, _ in 빈도.most_common(어휘상한)]
    번호 = {w: i for i, w in enumerate(어휘)}
    V = len(어휘)

    # 공기 카운트: 창 W 안의 (앞낱말 -> 뒷낱말), 거리 가중 1/t
    공기 = collections.defaultdict(collections.Counter)
    직접 = collections.defaultdict(collections.Counter)   # 거리 1 (미본 판정용)
    진입 = collections.Counter()
    행합 = collections.Counter()
    전체 = 0.0
    for s in 학습문:
        for j, b in enumerate(s):
            if b not in 번호:
                continue
            for t in range(1, W + 1):
                if j - t < 0:
                    break
                a = s[j - t]
                if a not in 번호:
                    continue
                무게 = 1.0 / t
                공기[a][b] += 무게
                진입[b] += 무게
                행합[a] += 무게
                전체 += 무게
                if t == 1:
                    직접[a][b] += 1

    # 문맥 분포 평활(CDS): 열 주변확률을 ^0.75 로 눌러 희귀어 과대평가를 줄인다
    if 변형 in ("cds", "sppmi_cds"):
        열가중 = {b: 진입[b] ** 0.75 for b in 진입}
        열합 = sum(열가중.values())
    else:
        열가중 = 진입
        열합 = 전체

    행, 열, 값 = [], [], []
    항목수 = 0
    for a, 이웃 in 공기.items():
        for b, n in 이웃.items():
            v = math.log2((n / 전체) / ((행합[a] / 전체) * (열가중[b] / 열합)))
            if 변형 in ("sppmi", "sppmi_cds"):
                v -= math.log2(시프트)
            if v > 0:
                행.append(번호[a]); 열.append(번호[b]); 값.append(v)
                항목수 += 1
    M = csr_matrix((값, (행, 열)), shape=(V, V))
    표초 = time.time() - 시작

    t0 = time.time()
    U, S, Vt = svds(M, k=d)
    순 = np.argsort(-S)
    L = U[:, 순] * np.sqrt(S[순])[None, :]
    R = Vt[순, :].T * np.sqrt(S[순])[None, :]
    척 = max(np.abs(L).max(), np.abs(R).max())
    L8 = np.round(L / 척 * 127).astype(np.int32)
    R8 = np.round(R / 척 * 127).astype(np.int32)
    svd초 = time.time() - t0

    빈도순 = sorted(어휘, key=lambda w: (-빈도[w], w))
    순위 = {w: i for i, w in enumerate(빈도순)}
    본직접 = {(a, b) for a in 직접 for b in 직접[a]}

    질의 = []
    for s in 시험문:
        for j in range(1, len(s)):
            a, b = s[j - 1], s[j]
            if a in 번호 and b in 번호 and (a, b) not in 본직접:
                질의.append(([s[j - 1 - t] for t in range(min(K최대, j))], b))
    rng.shuffle(질의)
    질의 = 질의[:1200]

    K표 = [k for k in (1, 3, 8, 16, 24, 32, 48, 64) if k <= K최대]
    미시 = {f"K{k}": [] for k in K표}
    실행 = 0
    for 문맥, b in 질의:
        i = 순위[b]
        풀 = [w for w in 빈도순[max(0, i - 창):i + 창 + 1] if w != b]
        if len(풀) < 후보수 - 1:
            continue
        후보 = [b] + rng.sample(풀, 후보수 - 1)
        rng.shuffle(후보)
        실행 += 1
        후번 = [번호[c] for c in 후보]
        Rc = R8[후번]
        for k in K표:
            z = np.zeros(d, dtype=np.float64)
            for t, w in enumerate(문맥[:k]):
                if w in 번호:
                    z += L8[번호[w]] / (t + 1)
            v = Rc @ z
            점 = {c: float(v[j2]) for j2, c in enumerate(후보)}
            최고 = max(점.values())
            선두 = [c for c, x in 점.items() if x == 최고]
            미시[f"K{k}"].append(int(len(선두) == 1 and 선두[0] == b))

    n = max(1, 실행)
    보고 = {
        "문장": len(문장들), "어휘": V, "공기창W": W, "변형": 변형,
        "시프트": 시프트, "d": d, "질의": 실행, "PPMI항목": 항목수,
        "표초": round(표초, 1), "SVD초": round(svd초, 1),
        "우연선%": round(100 / 후보수, 2),
        "문맥별정확도%": {k: round(100 * sum(v) / n, 2) for k, v in 미시.items()},
        "코드SHA256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()).hexdigest().upper(),
    }
    return 보고


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    W = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    변형 = sys.argv[3] if len(sys.argv) > 3 else "원본"
    시프트 = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0
    K최대 = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    dd = int(sys.argv[6]) if len(sys.argv) > 6 else 128
    보고 = 주(문장수, W, 변형, 시프트, K최대, dd)
    (뿌리 / f"glim3_claude25_ctx_{문장수}_W{W}_{변형}_d{dd}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} W={W} 변형={변형} 항목 {보고['PPMI항목']:,} "
          f"질의 {보고['질의']}")
    for k, v in 보고["문맥별정확도%"].items():
        print(f"  {k:4s} {v:6.2f}%")
