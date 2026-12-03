"""GLIM3 클로드_24 — 저장-정확도 곡선에 HDC(초고차원) 점 찍기

클로드_21이 그린 곡선에 표현 하나를 더 올린다. 파이프라인(PPMI 계산 / 미본 질의 /
빈도순위 인접 오답 / 짝부트스트랩)은 전부 그대로다.

왜 HDC 인가:
  클로드_03에서 '무작위해시 프로필'이 40만 문장에서 17.61%로 글몸 프로필 11.83%를
  이겼다. 그 무작위해시 프로필이 바로 HDC 의 bundle 이다 —
  단어마다 무작위 벡터를 주고 이웃들의 다수결로 프로필을 만든다.
  다른 점은 차원 하나뿐이었다(116비트). HDC 는 4,096~10,000을 쓴다.
  즉 원리는 이미 검증됐고 **차원만 안 올려본 상태**다.

여기서 재는 것:
  BSC(Binary Spatter Codes) 방식 — 무작위 이진 하이퍼벡터, bundle=다수결,
  유사도=popcount. torchhd 없이 numpy 로 같은 연산을 한다(PyTorch 의존 회피).

  left[a]  = bundle_{b∈이웃(a)} ( PPMI(a,b) 가중 )  -> 이진화
  right[b] = b 의 원자 하이퍼벡터
  score(a,b) = popcount( XNOR(left[a], right[b]) )

기준선: int8 d32 (1,920,000B, 39.58%) / 희소 PPMI (15,858,432B, 38.92%)
통과 조건: 같은 저장 예산에서 int8 곡선을 넘거나, 저장이 커도 유의하게 높을 것.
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
씨앗 = 25501
어휘상한 = 30000
후보수 = 8
이웃수 = 32
창 = 60
HDC차원 = (1024, 4096, 10000)
SVD차원 = (16, 32, 64, 128)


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


def 주(문장수: int):
    시작 = time.time()
    rng = random.Random(씨앗)
    nprng = np.random.default_rng(씨앗)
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

    표현 = {}

    # ---- SVD 기준선 -------------------------------------------------------
    t0 = time.time()
    U, S, Vt = svds(M, k=max(SVD차원))
    순 = np.argsort(-S)
    L전 = U[:, 순] * np.sqrt(S[순])[None, :]
    R전 = Vt[순, :].T * np.sqrt(S[순])[None, :]
    for d in SVD차원:
        Ld, Rd = L전[:, :d], R전[:, :d]
        척 = max(np.abs(Ld).max(), np.abs(Rd).max())
        표현[f"int8_d{d}"] = (np.round(Ld / 척 * 127), np.round(Rd / 척 * 127),
                             2 * V * d, "실수")
    svd초 = time.time() - t0

    # ---- HDC(BSC): 무작위 원자 하이퍼벡터 + PPMI 가중 bundle --------------
    hdc초 = {}
    HDC서명 = {}
    HDC극성 = {}
    for D in HDC차원:
        t1 = time.time()
        원자 = nprng.integers(0, 2, size=(V, D), dtype=np.int8)
        극성 = (원자.astype(np.int32) * 2 - 1)          # {0,1} -> {-1,+1}
        누적 = np.zeros((V, D), dtype=np.float32)
        for a, dd in 프로.items():
            ia = 번호[a]
            idx = np.fromiter((번호[b] for b in dd), dtype=np.int64, count=len(dd))
            w = np.fromiter(dd.values(), dtype=np.float32, count=len(dd))[:, None]
            누적[ia] = (극성[idx] * w).sum(axis=0)      # bundle (가중 다수결)
        왼 = np.where(누적 > 0, 1, -1).astype(np.int8)   # 이진화 (bundle)

        # 1단계 직접판: bundle 과 원자의 내적.
        # 이것은 'a 의 이웃 중에 b 가 있나'를 묻는 것이라 미본 쌍에서는 구조적으로
        # 신호가 0이다(60k에서 12.42%, 우연선 12.5%). 참고로만 남긴다.
        표현[f"hdc직접_D{D}"] = (왼.astype(np.float32), 극성.astype(np.float32),
                                 2 * V * D // 8, "이진")

        # 2단계 빌림판: 서명이 닮은 a' 를 찾아 그들의 bundle 을 합쳐 b 와 잰다.
        # 클로드_03의 무작위해시 프로필(17.61%)이 쓴 구조를 고차원으로 올린 것.
        HDC서명[D] = 왼
        HDC극성[D] = 극성.astype(np.int8)
        hdc초[D] = round(time.time() - t1, 1)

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

    def hdc빌림(D, a, 후보):
        """서명이 닮은 a' 32개를 popcount 로 찾아 그들의 bundle 을 합쳐 b 와 잰다.
           저장은 서명 V×D비트뿐 — 희소 프로필을 들고 있지 않는다."""
        S_ = HDC서명[D]
        ia = 번호[a]
        유사 = S_.astype(np.int32) @ S_[ia].astype(np.int32)   # D − 2·해밍
        유사[ia] = -10 ** 9
        이웃 = np.argpartition(-유사, 이웃수)[:이웃수]
        모음 = S_[이웃].sum(axis=0).astype(np.float32)
        v = HDC극성[D][[번호[c] for c in 후보]].astype(np.float32) @ 모음
        return {c: float(v[j]) for j, c in enumerate(후보)}

    이름들 = list(표현) + [f"hdc빌림_D{D}" for D in HDC차원] \
        + ["희소PPMI빌림", "진입차수"]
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
        후번 = [번호[c] for c in 후보]
        점수 = {}
        for k, (Ld, Rd, _, _) in 표현.items():
            v = Ld[ia] @ Rd[후번].T
            점수[k] = {c: float(v[j]) for j, c in enumerate(후보)}
        for D in HDC차원:
            점수[f"hdc빌림_D{D}"] = hdc빌림(D, a, 후보)
        점수["희소PPMI빌림"] = 희소빌림(a, 후보)
        점수["진입차수"] = {c: 진입[c] for c in 후보}
        for k in 이름들:
            v = 점수[k]
            최고 = max(v.values())
            선두 = [c for c, x in v.items() if x == 최고]
            미시[k].append(int(len(선두) == 1 and 선두[0] == b))

    n = max(1, 실행)
    희소바이트 = 항목수 * 8
    결과 = {}
    for k in 이름들:
        if k in 표현:
            바이트, 종류 = 표현[k][2], 표현[k][3]
        elif k.startswith("hdc빌림_D"):
            바이트, 종류 = V * int(k.split("D")[1]) // 8, "이진"
        elif k == "희소PPMI빌림":
            바이트, 종류 = 희소바이트, "기준"
        else:
            바이트, 종류 = 0, "기준"
        결과[k] = {"정확도%": round(100 * sum(미시[k]) / n, 2),
                   "저장바이트": int(바이트), "종류": 종류}

    # HDC 최고 팔 대 기준선 짝부트스트랩
    hdc최고 = max((k for k in 이름들 if k.startswith("hdc")),
                  key=lambda k: sum(미시[k]))
    브 = random.Random(씨앗 + 7)
    차이 = {k: [] for k in ("희소PPMI빌림", "int8_d32", "int8_d128")}
    for _ in range(2000):
        idx = [브.randrange(n) for _ in range(n)]
        기준 = sum(미시[hdc최고][i] for i in idx) / n
        for k in 차이:
            차이[k].append(기준 - sum(미시[k][i] for i in idx) / n)

    def 구간(v):
        v = sorted(v)
        return [round(100 * v[int(0.025 * len(v))], 2),
                round(100 * v[int(0.975 * len(v))], 2)]

    return {
        "문장": len(문장들), "어휘": V, "질의": 실행,
        "PPMI항목": 항목수, "희소바이트": int(희소바이트),
        "표초": round(표초, 1), "SVD초": round(svd초, 1), "HDC초": hdc초,
        "HDC최고": hdc최고,
        "HDC최고_짝부트95%": {k: 구간(v) for k, v in 차이.items()},
        "우연선%": round(100 / 후보수, 2),
        "결과": 결과,
        "코드SHA256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()).hexdigest().upper(),
    }


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    보고 = 주(문장수)
    (뿌리 / f"glim3_claude24_hdc_{문장수}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['어휘']} 질의 {보고['질의']} "
          f"희소 {보고['희소바이트']:,}B")
    항 = sorted(보고["결과"].items(), key=lambda kv: -kv[1]["정확도%"])
    print(f"{'표현':14s} {'종류':>5s} {'정확도':>8s} {'저장':>13s}")
    for k, v in 항:
        print(f"{k:14s} {v['종류']:>5s} {v['정확도%']:7.2f}% {v['저장바이트']:13,}B")
    print(f"HDC 최고 = {보고['HDC최고']}")
    for k, v in 보고["HDC최고_짝부트95%"].items():
        print(f"  vs {k}: {v}")
