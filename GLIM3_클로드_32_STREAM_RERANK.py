"""GLIM3 클로드_32 — 스트리밍 + 표면 연쇄 재순위

클로드_26/30 은 문장을 통째로 리스트에 들고 있었다. 1.8M 문장에서
`원문 + 쪼갠 + 슬라이스 사본`이 겹쳐 프로세스가 죽었다(실측 3회).
램 여유가 2GB대일 때는 어떤 규모도 못 돌린다.

이 판은 **문장을 저장하지 않는다.** 파일을 여러 번 훑으며 카운터만 남긴다.

  1패스: 어절 빈도 -> 어휘 확정, 꼬리 사전
  2패스: 학습 구간의 공기 카운트 -> SPPMI -> SVD
  3패스: 조정/시험 구간에서 질의만 뽑아 특징 벡터로 바꿔 저장
         (문장은 버리고 8후보 점수만 남긴다)

메모리는 어휘 크기 × d 와 공기 카운터에만 비례한다. 문장 수와 무관하다.
성능 계산은 클로드_26(양방향, β) 과 동일하므로 결과는 직접 비교된다.
"""
from __future__ import annotations

import collections
import gc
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
씨앗 = 26201
후보수 = 8
창 = 60
좌우비 = (0.3, 0.4, 0.5, 0.6)
음N = 5
시험시작 = 2000000     # 시험 문장은 파일 안 고정 구간에서만 뽑는다
시험문장수 = 200000


def 문장흐름(문장수: int):
    """파일에서 문장을 하나씩 흘려보낸다. 리스트로 모으지 않는다."""
    n = 0
    with io.open(본문경로, encoding="utf-8", errors="ignore") as f:
        for 줄 in f:
            줄 = 줄.strip()
            if len(줄) < 10:
                continue
            yield 줄.split()
            n += 1
            if n >= 문장수:
                return


def 주(문장수: int, W: int, 시프트: float, d: int, K: int, V상한: int,
       음절문장: int = 300000):
    시작 = time.time()
    rng = random.Random(씨앗)

    # ---- 1패스: 빈도와 꼬리 -------------------------------------------
    빈도 = collections.Counter()
    끝음절 = collections.Counter()
    총문장 = 0
    for s in 문장흐름(문장수):
        총문장 += 1
        for w in s:
            if w:
                끝음절[w[-1]] += 1
    꼬리 = {c for c, _ in 끝음절.most_common(40)}
    del 끝음절

    def 어간(w):
        return w[:-1] if len(w) >= 2 and w[-1] in 꼬리 else w

    # 시험 구간을 **파일 안 고정 위치**로 잡는다.
    # 이전 구조(앞 80% 학습 / 뒤 20% 시험)는 데이터 크기를 바꾸면 시험 문장도
    # 통째로 바뀌어, 서로 다른 시험지에서 나온 숫자를 비교하게 된다(실측: 1.4M
    # 75.00% > 1.8M 72.83%). 학습만 늘리고 시험은 같은 문장으로 고정한다.
    a1 = min(문장수, 시험시작)
    for i, s in enumerate(문장흐름(a1)):
        for w in s:
            빈도[어간(w)] += 1
    어휘 = [w for w, _ in 빈도.most_common(V상한)]
    번호 = {w: i for i, w in enumerate(어휘)}
    V = len(어휘)
    일패스초 = time.time() - 시작

    # ---- 2패스: 공기 카운트 -------------------------------------------
    t0 = time.time()
    공기 = collections.Counter()
    직접앞 = set()
    for i, s원 in enumerate(문장흐름(문장수)):
        if i >= a1:
            break
        s = [번호.get(어간(w), -1) for w in s원]
        for j, ib in enumerate(s):
            if ib < 0:
                continue
            for t in range(1, W + 1):
                if j - t < 0:
                    break
                ia = s[j - t]
                if ia < 0:
                    continue
                공기[(ia, ib)] += 1.0 / t
                if t == 1:
                    직접앞.add((ia, ib))
    이패스초 = time.time() - t0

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
    항목수 = len(값)
    del 공기
    gc.collect()
    M = csr_matrix((값, (행, 열)), shape=(V, V))
    del 행, 열, 값
    gc.collect()

    t1 = time.time()
    U, S, Vt = svds(M, k=d)
    del M
    gc.collect()
    순 = np.argsort(-S)
    L = (U[:, 순] * np.sqrt(S[순])[None, :]).astype(np.float32)
    R = (Vt[순, :].T * np.sqrt(S[순])[None, :]).astype(np.float32)
    del U, S, Vt
    gc.collect()
    척 = max(np.abs(L).max(), np.abs(R).max())
    L /= 척
    R /= 척
    svd초 = time.time() - t1

    # ---- 음절 표면 연쇄 모델 (다른 층위 신호) ---------------------------
    # 900k 실측에서 이 신호가 임베딩 단독 대비 +3.92%p, 95% [2.58, 5.33] 였다.
    # 표면 통계는 어절 공기보다 빨리 포화하므로 앞 음절문장 개만 쓴다.
    t음 = time.time()
    음표 = [collections.defaultdict(collections.Counter) for _ in range(음N)]
    for i, s원 in enumerate(문장흐름(min(음절문장, a1))):
        열c = [c if c != " " else "␣" for c in " ".join(s원)]
        for j, x in enumerate(열c):
            for o in range(음N):
                if j - o < 0:
                    break
                음표[o][tuple(열c[j - o:j])][x] += 1
    음합 = [{h: sum(v.values()) for h, v in 음표[o].items()} for o in range(음N)]
    음기호 = max(1, len(음표[0][()]))
    음초 = time.time() - t음

    def 음확률(h, c):
        o = len(h)
        if o == 0:
            표0 = 음표[0][()]
            n0 = 음합[0][()]
            return max(표0.get(c, 0) - 0.75, 0) / n0 + 0.75 * len(표0) / n0 / 음기호
        하위 = 음확률(h[1:], c)
        표o = 음표[o].get(h)
        if not 표o:
            return 하위
        n0 = 음합[o][h]
        return max(표o.get(c, 0) - 0.75, 0) / n0 + 0.75 * len(표o) / n0 * 하위

    def 연쇄점수(앞원, 후보원, 뒤원):
        열c = [c if c != " " else "␣"
               for c in " ".join(list(앞원) + [후보원] + list(뒤원))]
        시작칸 = len(" ".join(앞원)) + (1 if 앞원 else 0)
        끝칸 = min(len(열c), 시작칸 + len(후보원) + 5)
        합 = 0.0
        수 = 0
        for j in range(시작칸, 끝칸):
            h = tuple(열c[max(0, j - 음N + 1):j])
            합 += math.log2(max(음확률(h, 열c[j]), 1e-12))
            수 += 1
        return 합 / max(1, 수)

    빈도순 = sorted(어휘, key=lambda w: (-빈도[w], w))
    순위 = {w: i for i, w in enumerate(빈도순)}
    어간역 = collections.defaultdict(collections.Counter)
    for i, s원 in enumerate(문장흐름(min(음절문장, a1))):
        for w in s원:
            어간역[어간(w)][w] += 1

    # ---- 3패스: 시험 구간에서 질의를 특징으로 바꿔 저장 -----------------
    t2 = time.time()
    특징 = []
    for i, s원 in enumerate(문장흐름(시험시작 + 시험문장수)):
        if i < 시험시작:
            continue
        s = [어간(w) for w in s원]
        for j in range(1, len(s)):
            ia, ib = 번호.get(s[j - 1], -1), 번호.get(s[j], -1)
            if ia < 0 or ib < 0 or (ia, ib) in 직접앞:
                continue
            b = s[j]
            r = 순위[b]
            풀 = [w for w in 빈도순[max(0, r - 창):r + 창 + 1] if w != b]
            if len(풀) < 후보수 - 1:
                continue
            후보 = [b] + rng.sample(풀, 후보수 - 1)
            rng.shuffle(후보)
            후번 = [번호[c] for c in 후보]
            좌 = s[max(0, j - K):j][::-1]
            우 = s[j + 1:j + 1 + K]
            z좌 = np.zeros(d, dtype=np.float32)
            for t, w in enumerate(좌):
                if w in 번호:
                    z좌 += L[번호[w]] / (t + 1)
            z우 = np.zeros(d, dtype=np.float32)
            for t, w in enumerate(우):
                if w in 번호:
                    z우 += R[번호[w]] / (t + 1)
            앞원 = s원[max(0, j - 3):j]
            뒤원 = s원[j + 1:j + 3]
            연쇄 = np.array(
                [연쇄점수(앞원,
                          어간역[c].most_common(1)[0][0] if 어간역[c] else c,
                          뒤원) for c in 후보], dtype=np.float32)
            특징.append((R[후번] @ z좌, L[후번] @ z우, 연쇄, 후보.index(b)))
            if len(특징) >= 2400:
                break
        if len(특징) >= 2400:
            break
    삼패스초 = time.time() - t2

    # 앞 절반을 조정, 뒤 절반을 시험으로 쓴다(같은 구간이지만 질의가 다르다)
    반 = len(특징) // 2
    조정, 시험 = 특징[:반], 특징[반:]
    n = max(1, len(시험))

    def 정규(v):
        s = float(v.std())
        return (v - v.mean()) / s if s > 1e-9 else v * 0

    def 맞춤(모음, β, w):
        맞 = []
        for 왼, 오, 연쇄, 정답 in 모음:
            v = 정규(β * 왼 + (1 - β) * 오) + w * 정규(연쇄)
            맞.append(int(int(np.argmax(v)) == 정답 and (v == v.max()).sum() == 1))
        return 맞

    최적 = max(((β, w) for β in 좌우비
                for w in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3)),
               key=lambda p: sum(맞춤(조정, p[0], p[1])))
    β별 = max(좌우비, key=lambda β: sum(맞춤(조정, β, 0.0)))

    결과 = {}
    for 이름, β in [("왼쪽만", 1.0), ("오른쪽만", 0.0)] + \
            [(f"양방향_β{b}", b) for b in 좌우비]:
        맞 = []
        for 왼, 오, 연쇄, 정답 in 시험:
            v = β * 왼 + (1 - β) * 오
            맞.append(int(int(np.argmax(v)) == 정답 and (v == v.max()).sum() == 1))
        결과[이름] = 맞
    결과["임베단독_조정선택"] = 맞춤(시험, β별, 0.0)
    결과["표면재순위_조정선택"] = 맞춤(시험, 최적[0], 최적[1])

    보고 = {
        "문장": 총문장, "어휘": V, "W": W, "d": d, "K": K,
        "질의": n, "PPMI항목": 항목수,
        "1패스초": round(일패스초, 1), "2패스초": round(이패스초, 1),
        "SVD초": round(svd초, 1), "3패스초": round(삼패스초, 1),
        "우연선%": round(100 / 후보수, 2),
        "정확도%": {k: round(100 * sum(v) / n, 2) for k, v in 결과.items()},
    }
    최고 = max(결과, key=lambda k: sum(결과[k]))
    브 = random.Random(씨앗 + 7)
    diff = []
    for _ in range(2000):
        idx = [브.randrange(n) for _ in range(n)]
        diff.append(sum(결과[최고][i] for i in idx) / n
                    - sum(결과["왼쪽만"][i] for i in idx) / n)
    diff.sort()
    보고["최고팔"] = 최고
    보고["최고−왼쪽만_95%"] = [round(100 * diff[50], 2), round(100 * diff[1949], 2)]
    보고["코드SHA256"] = hashlib.sha256(
        Path(__file__).resolve().read_bytes()).hexdigest().upper()
    return 보고


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    W = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    시프트 = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    d = int(sys.argv[4]) if len(sys.argv) > 4 else 512
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 32
    V상한 = int(sys.argv[6]) if len(sys.argv) > 6 else 60000
    음절문장 = int(sys.argv[7]) if len(sys.argv) > 7 else 300000
    보고 = 주(문장수, W, 시프트, d, K, V상한, 음절문장)
    (뿌리 / f"glim3_claude32_rerank_{문장수}_d{d}_V{V상한}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['어휘']} W={W} d={d} K={K} "
          f"질의 {보고['질의']} 항목 {보고['PPMI항목']:,}")
    print(f"시간 1패스 {보고['1패스초']}s / 2패스 {보고['2패스초']}s / "
          f"SVD {보고['SVD초']}s / 3패스 {보고['3패스초']}s")
    for k, v in sorted(보고["정확도%"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:14s} {v:6.2f}%")
    print(f"최고 {보고['최고팔']} / 왼쪽만 대비 95% {보고['최고−왼쪽만_95%']}")
