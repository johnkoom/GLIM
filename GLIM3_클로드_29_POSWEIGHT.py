"""GLIM3 클로드_29 — 위치 가중 학습 + 상한 진단

사다리 (400k, 8지선다, 미본 쌍, 우연선 12.5%):
  42.42 → 51.58 → 66.50 → 68.08(d512, W5) → 68.25(d512, W3, β0.4)
  d=1024는 65.92로 하락, 거리별 분리차선 59.92 기각, 신호 앙상블 개선 0.

68%에서 포화 조짐이다. 남은 구조적 구멍 하나가 분명하다 —
문맥을 `Σ L[w_t]/t` 로 **합치기만** 해서 순서 정보가 없다.
'밥을 먹었다'와 '먹었다 밥을'이 같은 점수를 받는다.

이 판이 하는 것 둘:
  1) 위치별 가중 γ_t 를 held-out 조정 구간에서 좌표하강으로 학습한다.
     `1/t` 고정 대신 데이터가 위치 중요도를 정한다. 파라미터는 2K개(좌·우).
  2) **상한 진단** — 후보 8개를 전방위 정답으로 쳤을 때의 oracle,
     그리고 정답을 top-2/top-3 안에 넣는 비율을 함께 잰다.
     68%가 모델 한계인지 과제 천장인지 가른다.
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
씨앗 = 26001
어휘상한 = 30000
후보수 = 8
창 = 60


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

    def 특징(질의):
        """질의마다 (좌기여 K×8, 우기여 K×8, 정답칸) 을 미리 계산한다.
           위치 가중을 바꿔도 다시 계산할 필요가 없다."""
        모음 = []
        for 좌, 우, b in 질의:
            i = 순위[b]
            풀 = [w for w in 빈도순[max(0, i - 창):i + 창 + 1] if w != b]
            if len(풀) < 후보수 - 1:
                continue
            후보 = [b] + rng.sample(풀, 후보수 - 1)
            rng.shuffle(후보)
            후번 = [번호[c] for c in 후보]
            Rc, Lc = R[후번], L[후번]
            A = np.zeros((K, 후보수), dtype=np.float32)
            B = np.zeros((K, 후보수), dtype=np.float32)
            for t in range(K):
                if t < len(좌) and 좌[t] in 번호:
                    A[t] = Rc @ L[번호[좌[t]]]
                if t < len(우) and 우[t] in 번호:
                    B[t] = Lc @ R[번호[우[t]]]
            모음.append((A, B, 후보.index(b)))
        return 모음

    조정 = 특징(질의만들기(조정문, 800))
    시험 = 특징(질의만들기(시험문, 1200))

    def 맞춤(모음, γ좌, γ우, topk=1, 결합="합", 인자=0.0):
        """결합 방식:
             합      — Σ_t γ_t · 기여_t  (선형, 지금까지의 방식)
             상위k   — 문맥 중 기여가 큰 k칸만 평균 (잡음 문맥 무시)
             부드러운최대 — softmax 가중 합. 관련 높은 문맥에 집중한다(비선형).
           셋 다 파라미터 0이고 후보별로 문맥 가중이 달라진다."""
        맞 = []
        for A, B, 정답 in 모음:
            if 결합 == "합":
                v = γ좌 @ A + γ우 @ B
            else:
                기여 = np.vstack([A * γ좌[:, None], B * γ우[:, None]])
                if 결합 == "상위k":
                    k = max(1, int(인자))
                    부분 = np.sort(기여, axis=0)[-k:]
                    v = 부분.sum(axis=0)
                else:                                   # 부드러운최대
                    τ = max(1e-6, 인자)
                    z = 기여 / τ
                    z = z - z.max(axis=0, keepdims=True)
                    w = np.exp(z)
                    w /= w.sum(axis=0, keepdims=True)
                    v = (w * 기여).sum(axis=0)
            상위 = np.argsort(-v)[:topk]
            맞.append(int(정답 in 상위))
        return 맞

    # 기준: 1/t 고정 가중
    기본좌 = np.array([1.0 / (t + 1) for t in range(K)], dtype=np.float32) * 0.4
    기본우 = np.array([1.0 / (t + 1) for t in range(K)], dtype=np.float32) * 0.6
    기준정확 = 100 * sum(맞춤(시험, 기본좌, 기본우)) / max(1, len(시험))

    # 위치 가중 좌표하강 — 조정 구간에서만
    γ좌, γ우 = 기본좌.copy(), 기본우.copy()
    현재 = sum(맞춤(조정, γ좌, γ우))
    후보값 = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
    for _ in range(3):
        for 쪽 in ("좌", "우"):
            γ = γ좌 if 쪽 == "좌" else γ우
            for t in range(K):
                원값 = γ[t]
                최선 = (현재, 원값)
                for c in 후보값:
                    γ[t] = c * (1.0 / (t + 1))
                    점 = sum(맞춤(조정, γ좌, γ우))
                    if 점 > 최선[0]:
                        최선 = (점, γ[t])
                γ[t] = 최선[1]
                현재 = 최선[0]

    학습정확 = 100 * sum(맞춤(시험, γ좌, γ우)) / max(1, len(시험))
    top2 = 100 * sum(맞춤(시험, γ좌, γ우, 2)) / max(1, len(시험))
    top3 = 100 * sum(맞춤(시험, γ좌, γ우, 3)) / max(1, len(시험))

    # 결합 방식 비교 — 조정 구간에서 고르고 시험 구간에서 잰다
    결합표 = {}
    최선결합 = ("합", 0.0, sum(맞춤(조정, 기본좌, 기본우)))
    for k in (2, 3, 4, 6, 8):
        점 = sum(맞춤(조정, 기본좌, 기본우, 1, "상위k", k))
        결합표[f"상위k{k}"] = round(
            100 * sum(맞춤(시험, 기본좌, 기본우, 1, "상위k", k)) / max(1, len(시험)), 2)
        if 점 > 최선결합[2]:
            최선결합 = ("상위k", k, 점)
    for τ in (0.02, 0.05, 0.1, 0.2, 0.5):
        점 = sum(맞춤(조정, 기본좌, 기본우, 1, "부드러운최대", τ))
        결합표[f"softmax{τ}"] = round(
            100 * sum(맞춤(시험, 기본좌, 기본우, 1, "부드러운최대", τ)) / max(1, len(시험)), 2)
        if 점 > 최선결합[2]:
            최선결합 = ("부드러운최대", τ, 점)
    최선정확 = 100 * sum(
        맞춤(시험, 기본좌, 기본우, 1, 최선결합[0], 최선결합[1])) / max(1, len(시험))

    n = max(1, len(시험))
    보고 = {
        "문장": len(문장들), "어휘": V, "W": W, "d": d, "K": K,
        "질의": n, "표초": round(표초, 1), "SVD초": round(svd초, 1),
        "우연선%": round(100 / 후보수, 2),
        "고정1/t_top1%": round(기준정확, 2),
        "위치가중학습_top1%": round(학습정확, 2),
        "위치가중학습_top2%": round(top2, 2),
        "위치가중학습_top3%": round(top3, 2),
        "γ좌": [round(float(x), 3) for x in γ좌[:8]],
        "γ우": [round(float(x), 3) for x in γ우[:8]],
        "결합표%": 결합표,
        "조정선택결합": [최선결합[0], 최선결합[1]],
        "조정선택결합_top1%": round(최선정확, 2),
    }
    브 = random.Random(씨앗 + 7)
    a딸 = 맞춤(시험, γ좌, γ우)
    b딸 = 맞춤(시험, 기본좌, 기본우)
    diff = []
    for _ in range(2000):
        idx = [브.randrange(n) for _ in range(n)]
        diff.append(sum(a딸[i] for i in idx) / n - sum(b딸[i] for i in idx) / n)
    diff.sort()
    보고["학습−고정_95%"] = [round(100 * diff[50], 2), round(100 * diff[1949], 2)]
    보고["코드SHA256"] = hashlib.sha256(
        Path(__file__).resolve().read_bytes()).hexdigest().upper()
    return 보고


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    W = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    시프트 = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    d = int(sys.argv[4]) if len(sys.argv) > 4 else 512
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    보고 = 주(문장수, W, 시프트, d, K)
    (뿌리 / f"glim3_claude29_pos_{문장수}_W{W}_d{d}_K{K}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} W={W} d={d} K={K} 질의 {보고['질의']}")
    print(f"  고정 1/t      top1 {보고['고정1/t_top1%']}%")
    print(f"  위치가중 학습  top1 {보고['위치가중학습_top1%']}%  "
          f"top2 {보고['위치가중학습_top2%']}%  top3 {보고['위치가중학습_top3%']}%")
    print(f"  학습−고정 95% {보고['학습−고정_95%']}")
    print(f"  γ좌 {보고['γ좌']}")
    print(f"  γ우 {보고['γ우']}")
