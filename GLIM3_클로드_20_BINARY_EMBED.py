"""GLIM3 클로드_20 — 의미 학습: PPMI를 고정 크기 이진 표현으로 접는다

지금까지의 병목:
  클로드_06/235는 미본 연결에서 이겼지만 PPMI 프로필 198만 종을 통째로 들고 있었다.
  데이터가 10배면 저장도 10배 — 학습이 아니라 기억이었고, 그래서 확장이 막혔다.
  클로드_07의 SimHash 압축은 실패했다(top10 3.42% vs 희소 4.33%). 이유는 두 가지다.
    (a) 무작위 프로젝션은 데이터 구조를 전혀 쓰지 않는다
    (b) 서명을 '이웃 찾기'에만 쓰고 빌림은 여전히 희소 프로필로 했다

클로드_20:
  PPMI 행렬을 절단 SVD로 d차원에 접고, **부호만 남겨 이진화**한다.
  예측도 전부 그 이진 표현 안에서 한다 — 희소 프로필을 조회하지 않는다.

    score(a, b) = popcount(XNOR(L[a], R[b]))        (부호 일치 수)

  L, R 은 각각 V×d 비트. V=30,000 / d=256이면 둘 합쳐 1.92MB 고정이다.
  **데이터가 늘어도 커지지 않는다.** SVD 는 학습 1회성 float 연산이고,
  추론은 전부 popcount다.

대조군:
  희소PPMI빌림 : 클로드_235 주력 (저장이 데이터에 비례하는 기억형)
  무작위이진   : 같은 폭의 무작위 프로젝션 부호 (클로드_07이 쓴 방식)
  실수SVD      : 이진화 전 float 내적 — 이진화로 잃은 양을 재는 상한
  빈도 / 진입차수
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
씨앗 = 25101
어휘상한 = 30000
ITQ반복 = 30
후보수 = 8
이웃수 = 32
창 = 60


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


def 꼬리사전(문장들, 상위=40):
    끝 = collections.Counter()
    for s in 문장들:
        for w in s:
            if w:
                끝[w[-1]] += 1
    return {c for c, _ in 끝.most_common(상위)}


def 어간(w, 꼬리):
    return w[:-1] if len(w) >= 2 and w[-1] in 꼬리 else w


def 주(문장수: int, d: int):
    시작 = time.time()
    rng = random.Random(씨앗)
    원 = 코퍼스읽기(문장수)
    꼬리 = 꼬리사전(원)
    문장들 = [[어간(w, 꼬리) for w in s] for s in 원]
    a1 = int(len(문장들) * 0.8)
    학습문, 시험문 = 문장들[:a1], 문장들[a1:]

    빈도 = collections.Counter()
    for s in 학습문:
        빈도.update(s)
    어휘 = [w for w, _ in 빈도.most_common(어휘상한)]
    번호 = {w: i for i, w in enumerate(어휘)}
    V = len(어휘)

    행, 열, 값 = [], [], []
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
    표만들기초 = time.time() - 시작

    # ---- 학습축: PPMI -> d차원 -> 부호 이진화 ------------------------------
    t0 = time.time()
    U, S, Vt = svds(M, k=d)
    순 = np.argsort(-S)
    U, S, Vt = U[:, 순], S[순], Vt[순, :]
    L실수 = U * np.sqrt(S)[None, :]
    R실수 = (Vt.T) * np.sqrt(S)[None, :]

    # 부호만 취하면 양자화 오차가 크다(60k에서 30.47%→23.93%).
    # ITQ: 직교 회전을 반복 최적화해 부호화 오차를 줄인다. 회전은 학습 1회성이고
    # 결과는 여전히 이진이므로 추론은 popcount 그대로다.
    회전 = np.linalg.qr(np.random.default_rng(씨앗).normal(size=(d, d)))[0]
    합 = np.vstack([L실수, R실수])
    for _ in range(ITQ반복):
        B = np.sign(합 @ 회전)
        B[B == 0] = 1
        U2, _, Vt2 = np.linalg.svd(B.T @ 합, full_matrices=False)
        회전 = (U2 @ Vt2).T
    L = ((L실수 @ 회전) > 0).astype(np.uint8)
    R = ((R실수 @ 회전) > 0).astype(np.uint8)
    학습초 = time.time() - t0

    nprng = np.random.default_rng(씨앗)
    P = nprng.normal(size=(V, d))
    L무 = (M @ P > 0).astype(np.uint8)
    R무 = (M.T @ P > 0).astype(np.uint8)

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

    def 인접풀(b):
        i = 순위[b]
        return [w for w in 빈도순[max(0, i - 창):i + 창 + 1] if w != b]

    본쌍 = {(a, b) for a in C for b in C[a]}
    질의 = []
    for s in 시험문:
        for a, b in zip(s, s[1:]):
            if a in 번호 and b in 번호 and (a, b) not in 본쌍 and a in 프로:
                질의.append((a, b))
    rng.shuffle(질의)
    질의 = 질의[:1500]

    팔 = ("이진임베딩", "실수SVD", "무작위이진", "희소PPMI빌림", "진입차수", "빈도")
    미시 = {k: [] for k in 팔}
    실행 = 0
    t1 = time.time()
    for a, b in 질의:
        풀 = 인접풀(b)
        if len(풀) < 후보수 - 1:
            continue
        후보 = [b] + rng.sample(풀, 후보수 - 1)
        rng.shuffle(후보)
        실행 += 1
        ia = 번호[a]
        점수 = {
            "이진임베딩": {c: int((L[ia] == R[번호[c]]).sum()) for c in 후보},
            "실수SVD": {c: float(L실수[ia] @ R실수[번호[c]]) for c in 후보},
            "무작위이진": {c: int((L무[ia] == R무[번호[c]]).sum()) for c in 후보},
            "희소PPMI빌림": 희소빌림(a, 후보),
            "진입차수": {c: 진입[c] for c in 후보},
            "빈도": {c: 빈도[c] for c in 후보},
        }
        for k in 팔:
            v = 점수[k]
            최고 = max(v.values())
            선두 = [c for c, x in v.items() if x == 최고]
            미시[k].append(int(len(선두) == 1 and 선두[0] == b))
    추론초 = time.time() - t1

    n = max(1, 실행)
    희소바이트 = 항목수 * 8
    이진바이트 = 2 * V * d / 8
    보고 = {
        "문장": len(문장들), "어휘": V, "d": d, "질의": 실행,
        "PPMI항목": 항목수,
        "저장_희소바이트": int(희소바이트),
        "저장_이진바이트": int(이진바이트),
        "압축배율": round(희소바이트 / max(1, 이진바이트), 1),
        "표만들기초": round(표만들기초, 1), "SVD초": round(학습초, 1),
        "추론_질의당ms": round(1000 * 추론초 / n, 3),
        "우연선%": round(100 / 후보수, 2),
        "정확도%": {k: round(100 * sum(v) / n, 2) for k, v in 미시.items()},
    }

    주력 = "이진임베딩"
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
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    d = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    보고 = 주(문장수, d)
    (뿌리 / f"glim3_claude20_embed_{문장수}_d{d}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['어휘']} d={d} 질의 {보고['질의']}")
    print(f"저장: 희소 {보고['저장_희소바이트']:,}B → 이진 {보고['저장_이진바이트']:,}B "
          f"= {보고['압축배율']}배 압축 / SVD {보고['SVD초']}초 / "
          f"추론 {보고['추론_질의당ms']}ms")
    for k, v in 보고["정확도%"].items():
        print(f"  {k:14s} {v:6.2f}%")
    print("최강대조군대비 95%:", 보고["최강대조군대비95%"])
