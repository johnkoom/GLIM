"""GLIM3 클로드_23 — 저차원 의미 학습기를 언어모델에 물려 BPC를 잰다

클로드_22에서 학습축이 열렸다(저장 −52%에 정확도 +3.5%p). 그 표현이 출력축의
표준 지표인 BPC까지 밀어내는지가 이 판의 질문이다.

  기준선 : 클로드_11 음절 n-gram, 32만 문장 N=5에서 BPC 3.349
           (그 이상은 표가 메모리에 안 들어가 멈췄다)
  101    : BPC 3.5790643468 (135 판정문 기록)

구조:
  음절 PPMI 행렬(1,783×1,783)을 d차원으로 접어 L, R 을 얻는다. 저장 수백 KB다.
  임베딩 예측:  P_emb(x | h) = softmax( Σ_{c∈h} L[c] · R[x] )
  최종:         P(x | h) = λ·P_ngram(x|h) + (1−λ)·P_emb(x|h)
  λ 는 held-out EM 으로 추정한다(파라미터 1개, 역전파 0).

임베딩이 실제로 기여하는지는 λ 가 말해준다 — λ=1 이면 n-gram만 쓴 것이고,
그때 BPC 는 기준선과 같아야 한다.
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
씨앗 = 25401
공백 = "␣"
할인 = 0.75


def 코퍼스읽기(문장수):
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


def 주(문장수: int, N: int, d: int, 임베창: int):
    시작 = time.time()
    rng = random.Random(씨앗)
    문장들 = 코퍼스읽기(문장수)
    a1 = int(len(문장들) * 0.75)
    a2 = int(len(문장들) * 0.85)
    학습문, 조정문, 시험문 = 문장들[:a1], 문장들[a1:a2], 문장들[a2:]

    # ---- 음절 n-gram (클로드_11과 동일) -----------------------------------
    표 = [collections.defaultdict(collections.Counter) for _ in range(N)]
    for s in 학습문:
        for j, x in enumerate(s):
            for o in range(N):
                if j - o < 0:
                    break
                표[o][tuple(s[j - o:j])][x] += 1
    행합 = [{h: sum(v.values()) for h, v in 표[o].items()} for o in range(N)]
    어휘 = sorted(표[0][()].keys())
    번호 = {c: i for i, c in enumerate(어휘)}
    V = len(어휘)
    엔트리 = sum(len(v) for o in range(N) for v in 표[o].values())
    유니 = 표[0][()]
    유니합 = 행합[0][()]
    ngram초 = time.time() - 시작

    def P_ngram(h, x):
        o = len(h)
        if o == 0:
            return max(유니.get(x, 0) - 할인, 0) / 유니합 + \
                할인 * len(유니) / 유니합 / V
        하위 = P_ngram(h[1:], x)
        표o = 표[o].get(h)
        if not 표o:
            return 하위
        n = 행합[o][h]
        return max(표o.get(x, 0) - 할인, 0) / n + 할인 * len(표o) / n * 하위

    # ---- 저차원 의미 학습기: 음절 PPMI -> d차원 --------------------------
    t0 = time.time()
    창카운트 = collections.defaultdict(collections.Counter)
    진입 = collections.Counter()
    전체 = 0
    for s in 학습문:
        for j, b in enumerate(s):
            for t in range(1, 임베창 + 1):
                if j - t < 0:
                    break
                a = s[j - t]
                창카운트[a][b] += 1
                진입[b] += 1
                전체 += 1
    행합2 = {a: sum(v.values()) for a, v in 창카운트.items()}
    행, 열, 값 = [], [], []
    for a, 이웃 in 창카운트.items():
        for b, n in 이웃.items():
            v = math.log2(n * 전체 / (행합2[a] * 진입[b]))
            if v > 0:
                행.append(번호[a]); 열.append(번호[b]); 값.append(v)
    M = csr_matrix((값, (행, 열)), shape=(V, V))
    k = min(d, min(M.shape) - 1)
    U, S, Vt = svds(M, k=k)
    순 = np.argsort(-S)
    L = (U[:, 순] * np.sqrt(S[순])[None, :])
    R = (Vt[순, :].T * np.sqrt(S[순])[None, :])
    임베초 = time.time() - t0
    임베바이트 = 2 * V * k * 4

    def P_emb(h):
        """문맥 음절들의 L 을 더해 R 과 내적 -> softmax. 전체 어휘 분포."""
        if not h:
            z = np.zeros(k)
        else:
            z = L[[번호[c] for c in h if c in 번호]].sum(axis=0) \
                if any(c in 번호 for c in h) else np.zeros(k)
        s = R @ z
        s = s - s.max()
        e = np.exp(s)
        return e / e.sum()

    def 표본(문장들_, 상한):
        표b = []
        for s in 문장들_:
            for j in range(len(s)):
                표b.append((tuple(s[max(0, j - N + 1):j]), s[j]))
        rng.shuffle(표b)
        return 표b[:상한]

    조정표 = 표본(조정문, 1500)
    시험표 = 표본(시험문, 2500)

    # ---- λ 를 held-out EM 으로 (파라미터 1개, 역전파 0) -------------------
    λ = 0.5
    for _ in range(15):
        분자n = 분자e = 0.0
        for h, x in 조정표:
            pn = P_ngram(h, x)
            pe = float(P_emb(h[-임베창:])[번호[x]]) if x in 번호 else 1e-12
            a_, b_ = λ * pn, (1 - λ) * pe
            t = a_ + b_
            if t <= 0:
                continue
            분자n += a_ / t
            분자e += b_ / t
        s = 분자n + 분자e
        if s > 0:
            λ = 분자n / s

    def 평가(모드):
        비트 = 0.0
        n = top1 = top10 = 0
        for h, x in 시험표:
            if 모드 == "ngram":
                p = P_ngram(h, x)
            elif 모드 == "emb":
                p = float(P_emb(h[-임베창:])[번호[x]]) if x in 번호 else 1e-12
            else:
                pn = P_ngram(h, x)
                pe = float(P_emb(h[-임베창:])[번호[x]]) if x in 번호 else 0.0
                p = λ * pn + (1 - λ) * pe
            비트 += -math.log2(max(p, 1e-12))
            if 모드 != "ngram":
                pe전 = P_emb(h[-임베창:])
            if 모드 == "emb":
                점 = pe전
            elif 모드 == "혼합":
                점 = (1 - λ) * pe전 + λ * np.array(
                    [P_ngram(h, w) for w in 어휘])
            else:
                점 = np.array([P_ngram(h, w) for w in 어휘])
            상위 = np.argsort(-점)[:10]
            top1 += int(어휘[상위[0]] == x)
            top10 += int(any(어휘[i] == x for i in 상위))
            n += 1
        return {"BPC": round(비트 / max(1, n), 4),
                "top1%": round(100 * top1 / max(1, n), 2),
                "top10%": round(100 * top10 / max(1, n), 2)}

    t1 = time.time()
    결과 = {m: 평가(m) for m in ("ngram", "emb", "혼합")}
    평가초 = time.time() - t1

    return {
        "문장": len(문장들), "음절어휘": V, "N": N, "d": k, "임베창": 임베창,
        "λ_ngram비중": round(λ, 4),
        "ngram엔트리": 엔트리, "임베딩바이트": int(임베바이트),
        "ngram초": round(ngram초, 1), "임베초": round(임베초, 1),
        "평가초": round(평가초, 1), "시험표본": len(시험표),
        "결과": 결과,
        "101_BPC": 3.5790643468,
        "코드SHA256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()).hexdigest().upper(),
    }


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 320000
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    d = int(sys.argv[3]) if len(sys.argv) > 3 else 128
    임베창 = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    보고 = 주(문장수, N, d, 임베창)
    (뿌리 / f"glim3_claude23_bpc_{문장수}_N{N}_d{d}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['음절어휘']} N={N} d={보고['d']} "
          f"임베창 {임베창} λ(ngram비중) {보고['λ_ngram비중']}")
    print(f"저장: n-gram {보고['ngram엔트리']:,}엔트리 / "
          f"임베딩 {보고['임베딩바이트']:,}B")
    for m, r in 보고["결과"].items():
        print(f"  {m:6s} BPC {r['BPC']:8.4f}  top1 {r['top1%']:6}%  "
              f"top10 {r['top10%']:6}%")
    print(f"  101    BPC {보고['101_BPC']}")
