"""GLIM3 클로드_26 — 양방향 문맥

클로드_25에서 51.58%까지 왔다(W=5, SPPMI shift5, d=256, K16~48).
남은 한계가 분명하다 — **왼쪽 문맥만 본다.** '다음 낱말 맞히기'는 본질적으로
여러 답이 가능한 과제여서 천장이 낮다.

빈칸의 **오른쪽 문맥**을 함께 쓰면 정답이 훨씬 결정적이 된다.

    score(b) = <Σ_t L[좌_t]/t , R[b]>  +  <L[b] , Σ_t R[우_t]/t>

  왼쪽 항: 앞 낱말들이 b 를 뒤에 데려올 확률
  오른쪽 항: b 가 뒤 낱말들을 데려올 확률
  둘 다 같은 L, R 에서 나온다 — 새 파라미터 0.

미본 조건과 오답 표집은 클로드_25 그대로다.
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
씨앗 = 25701
어휘상한 = 30000
후보수 = 8
창 = 60
좌우비 = (0.15, 0.2, 0.25, 0.3, 0.4)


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


def 주(문장수: int, W: int, 시프트: float, d: int, K: int, 어휘상한: int = 30000):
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

    공기 = collections.defaultdict(collections.Counter)
    직접 = set()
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
                    직접.add((a, b))

    행, 열, 값 = [], [], []
    항목수 = 0
    for a, 이웃 in 공기.items():
        for b, n in 이웃.items():
            v = math.log2((n * 전체) / (행합[a] * 진입[b])) - math.log2(시프트)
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
    L8 = (L / 척 * 127).astype(np.float32)
    R8 = (R / 척 * 127).astype(np.float32)
    svd초 = time.time() - t0

    빈도순 = sorted(어휘, key=lambda w: (-빈도[w], w))
    순위 = {w: i for i, w in enumerate(빈도순)}

    질의 = []
    for s in 시험문:
        for j in range(1, len(s)):
            a, b = s[j - 1], s[j]
            if a in 번호 and b in 번호 and (a, b) not in 직접:
                질의.append((s[max(0, j - K):j][::-1], s[j + 1:j + 1 + K], b))
    rng.shuffle(질의)
    질의 = 질의[:1200]

    팔 = ["왼쪽만", "오른쪽만", "양방향"] + [f"양방향_β{b}" for b in 좌우비]
    미시 = {k: [] for k in 팔}
    실행 = 0
    for 좌, 우, b in 질의:
        i = 순위[b]
        풀 = [w for w in 빈도순[max(0, i - 창):i + 창 + 1] if w != b]
        if len(풀) < 후보수 - 1:
            continue
        후보 = [b] + rng.sample(풀, 후보수 - 1)
        rng.shuffle(후보)
        실행 += 1
        후번 = [번호[c] for c in 후보]

        z좌 = np.zeros(d, dtype=np.float32)
        for t, w in enumerate(좌):
            if w in 번호:
                z좌 += L8[번호[w]] / (t + 1)
        z우 = np.zeros(d, dtype=np.float32)
        for t, w in enumerate(우):
            if w in 번호:
                z우 += R8[번호[w]] / (t + 1)

        왼점 = R8[후번] @ z좌
        오른점 = L8[후번] @ z우
        # 한국어는 후행 문맥이 더 정보적이다(오른쪽만 57.33% > 왼쪽만 53.00%).
        # 좌우 비중을 여러 값으로 함께 잰다.
        조합 = [("양방향", 왼점 + 오른점)]
        for β in 좌우비:
            조합.append((f"양방향_β{β}", β * 왼점 + (1 - β) * 오른점))
        for k, v in [("왼쪽만", 왼점), ("오른쪽만", 오른점)] + 조합:
            점 = {c: float(v[j2]) for j2, c in enumerate(후보)}
            최고 = max(점.values())
            선두 = [c for c, x in 점.items() if x == 최고]
            미시[k].append(int(len(선두) == 1 and 선두[0] == b))

    n = max(1, 실행)
    보고 = {
        "문장": len(문장들), "어휘": V, "W": W, "시프트": 시프트,
        "d": d, "K": K, "질의": 실행, "PPMI항목": 항목수,
        "표초": round(표초, 1), "SVD초": round(svd초, 1),
        "우연선%": round(100 / 후보수, 2),
        "정확도%": {k: round(100 * sum(v) / n, 2) for k, v in 미시.items()},
    }
    브 = random.Random(씨앗 + 7)
    diff = []
    for _ in range(2000):
        idx = [브.randrange(n) for _ in range(n)]
        diff.append(sum(미시["양방향"][i] for i in idx) / n
                    - sum(미시["왼쪽만"][i] for i in idx) / n)
    diff.sort()
    보고["양방향_왼쪽만_대비95%"] = [round(100 * diff[50], 2),
                                    round(100 * diff[1949], 2)]
    보고["코드SHA256"] = hashlib.sha256(
        Path(__file__).resolve().read_bytes()).hexdigest().upper()
    return 보고


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    W = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    시프트 = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    d = int(sys.argv[4]) if len(sys.argv) > 4 else 256
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 24
    V상한 = int(sys.argv[6]) if len(sys.argv) > 6 else 30000
    보고 = 주(문장수, W, 시프트, d, K, V상한)
    (뿌리 / f"glim3_claude26_bidir_{문장수}_W{W}_d{d}_K{K}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} W={W} d={d} K={K} 질의 {보고['질의']} "
          f"항목 {보고['PPMI항목']:,}")
    for k, v in 보고["정확도%"].items():
        print(f"  {k:8s} {v:6.2f}%")
    print("양방향−왼쪽만 95%:", 보고["양방향_왼쪽만_대비95%"])
