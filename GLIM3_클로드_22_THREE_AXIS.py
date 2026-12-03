"""GLIM3 클로드_22 — 저차원 의미 학습기의 3축 동시 측정

클로드_21이 확정한 것 (400k):
  int8_d128  42.42%  /  7.68MB
  희소 PPMI  38.92%  / 15.86MB      짝부트 95% [0.75, 6.17] — 유의
  저장 절반 이하로 정확도가 3.5%p 높다. 학습축이 열렸다.

이 판은 같은 표현으로 **추론과 출력을 함께** 잰다.
오빠 가설 "학습이 되면 추론과 출력도 같이 좋아진다"의 직접 검증이다.

  학습축 : 저장 바이트 (데이터가 늘어도 고정인가)
  추론축 : 미본 연결 8지선다 정확도
  출력축 : 어휘 30,000 전체 개방형 랭킹 — top1 / top10 / MRR

대조군은 클로드_235/06의 희소 PPMI 빌림(기억형)이다. 같은 코퍼스·분할·질의를 쓴다.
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
씨앗 = 25301
어휘상한 = 30000
후보수 = 8
이웃수 = 32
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


def 주(문장수: int, d: int, 사전가중: float = 1.0):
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
    U, S, Vt = svds(M, k=d)
    순 = np.argsort(-S)
    U, S, Vt = U[:, 순], S[순], Vt[순, :]
    L = U * np.sqrt(S)[None, :]
    R = (Vt.T) * np.sqrt(S)[None, :]
    척 = max(np.abs(L).max(), np.abs(R).max())
    L8 = np.round(L / 척 * 127).astype(np.int8)
    R8 = np.round(R / 척 * 127).astype(np.int8)
    학습초 = time.time() - t0

    역색인 = collections.defaultdict(list)
    for a, dd in 프로.items():
        for b in dd:
            역색인[b].append(a)

    def 희소분포(a):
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
        return s

    로그진입 = np.array([math.log2(진입[w] + 1) for w in 어휘])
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

    팔 = ("저차원학습기", "희소PPMI기억형")
    선택 = {k: [] for k in 팔}
    출력 = {k: {"top1": 0, "top10": 0, "mrr": 0.0} for k in 팔}
    실행 = 0
    추론초 = 출력초 = 0.0

    for a, b in 질의:
        i = 순위[b]
        풀 = [w for w in 빈도순[max(0, i - 창):i + 창 + 1] if w != b]
        if len(풀) < 후보수 - 1:
            continue
        후보 = [b] + rng.sample(풀, 후보수 - 1)
        rng.shuffle(후보)
        실행 += 1
        ia = 번호[a]

        # --- 추론축: 8지선다 --------------------------------------------
        t1 = time.time()
        후번 = [번호[c] for c in 후보]
        v = L8[ia].astype(np.int32) @ R8[후번].T.astype(np.int32)
        점1 = {c: int(v[j]) for j, c in enumerate(후보)}
        추론초 += time.time() - t1
        희소 = 희소분포(a)
        점2 = {c: 희소[c] for c in 후보}
        for k, 점 in (("저차원학습기", 점1), ("희소PPMI기억형", 점2)):
            최고 = max(점.values())
            선두 = [c for c, x in 점.items() if x == 최고]
            선택[k].append(int(len(선두) == 1 and 선두[0] == b))

        # --- 출력축: 어휘 전체 개방형 랭킹 -------------------------------
        # PPMI 는 희귀어에 높은 점수를 준다. 8지선다는 후보를 빈도로 맞춰 그 편향이
        # 상쇄되지만 개방형 랭킹에서는 희귀어가 상위를 덮는다. 그래서 사전확률
        # 항을 더한다 — 두 팔에 동일하게 적용하므로 비교는 공정하다.
        t2 = time.time()
        전체점 = (L8[ia].astype(np.float64) @ R8.T.astype(np.float64)) / 127.0
        전체점 = 전체점 + 사전가중 * 로그진입
        출력초 += time.time() - t2
        순서 = np.argsort(-전체점)
        상위 = 순서[:10]
        자리 = int(np.where(순서 == 번호[b])[0][0])
        출력["저차원학습기"]["top1"] += int(상위[0] == 번호[b])
        출력["저차원학습기"]["top10"] += int(번호[b] in 상위)
        출력["저차원학습기"]["mrr"] += 1.0 / (자리 + 1)

        희소보정 = {w: v + 사전가중 * math.log2(진입[w] + 1) for w, v in 희소.items()}
        전순 = sorted(희소보정.items(), key=lambda kv: (-kv[1], kv[0]))
        상위2 = [w for w, _ in 전순[:10]]
        자리2 = next((j for j, (w, _) in enumerate(전순) if w == b), None)
        출력["희소PPMI기억형"]["top1"] += int(bool(전순) and 전순[0][0] == b)
        출력["희소PPMI기억형"]["top10"] += int(b in 상위2)
        출력["희소PPMI기억형"]["mrr"] += (1.0 / (자리2 + 1)) if 자리2 is not None else 0.0

    n = max(1, 실행)
    희소바이트 = 항목수 * 8
    이진바이트 = 2 * V * d
    보고 = {
        "문장": len(문장들), "어휘": V, "d": d, "질의": 실행,
        "PPMI항목": 항목수,
        "학습축": {"저차원학습기_바이트": int(이진바이트),
                   "희소기억형_바이트": int(희소바이트),
                   "압축배율": round(희소바이트 / max(1, 이진바이트), 2)},
        "추론축": {k: round(100 * sum(v) / n, 2) for k, v in 선택.items()},
        "출력축": {k: {"top1%": round(100 * v["top1"] / n, 2),
                       "top10%": round(100 * v["top10"] / n, 2),
                       "MRR": round(v["mrr"] / n, 4)} for k, v in 출력.items()},
        "우연선%": round(100 / 후보수, 2),
        "표초": round(표초, 1), "SVD초": round(학습초, 1),
        "추론_질의당ms": round(1000 * 추론초 / n, 3),
        "출력_질의당ms": round(1000 * 출력초 / n, 3),
    }

    브 = random.Random(씨앗 + 7)
    diff = []
    for _ in range(2000):
        idx = [브.randrange(n) for _ in range(n)]
        diff.append(sum(선택["저차원학습기"][i] for i in idx) / n
                    - sum(선택["희소PPMI기억형"][i] for i in idx) / n)
    diff.sort()
    보고["추론축_짝부트95%"] = [round(100 * diff[50], 2), round(100 * diff[1949], 2)]
    보고["코드SHA256"] = hashlib.sha256(
        Path(__file__).resolve().read_bytes()).hexdigest().upper()
    return 보고


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    d = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    사전가중 = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    보고 = 주(문장수, d, 사전가중)
    (뿌리 / f"glim3_claude22_threeaxis_{문장수}_d{d}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    학 = 보고["학습축"]
    print(f"문장 {보고['문장']} 어휘 {보고['어휘']} d={d} 질의 {보고['질의']}")
    print(f"[학습축] 저차원 {학['저차원학습기_바이트']:,}B vs "
          f"희소 {학['희소기억형_바이트']:,}B = {학['압축배율']}배 압축")
    print(f"[추론축] 저차원 {보고['추론축']['저차원학습기']}%  "
          f"희소 {보고['추론축']['희소PPMI기억형']}%  "
          f"짝부트95% {보고['추론축_짝부트95%']}  (우연선 {보고['우연선%']}%)")
    for k, v in 보고["출력축"].items():
        print(f"[출력축] {k:16s} top1 {v['top1%']:6}%  top10 {v['top10%']:6}%  "
              f"MRR {v['MRR']}")
    print(f"속도: 추론 {보고['추론_질의당ms']}ms / 출력 {보고['출력_질의당ms']}ms")
