"""GLIM3 클로드_09 — 확률 언어모델 (출력축을 여는 판)

클로드_08까지는 랭킹만 냈다. 랭킹은 BPC로 환산되지 않으므로 글림1(2.5)·
글림3_101(3.58)과 비교할 수 없었다. 09는 알고리즘을 확률 모델로 재구성한다.

  P(b | 문맥) = Σ_d λ_d · P_d(b | a_d)  +  λ_0 · P_uni(b)

  P_d(b|a) : 거리 d 장의 조건부 확률. a 가 그 장에서 미본이면
             이웃빌림(등록) 또는 글몸 다리(미등록)로 대체 분포를 만든다.
  λ        : 거리별 혼합 가중. **held-out 에서 추정하는 진짜 학습 파라미터**
             (K+1개). 역전파 없이 EM 한 종류로 푼다.

세 축이 한 모델에서 동시에 측정된다.
  학습: λ 추정 + 고정 크기 파라미터 수
  추론: 미본 문맥에서 빌림이 확률을 개선하는가
  출력: BPC (낮을수록 좋음) + top1/top10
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glim_encoder import encode_syllable  # noqa: E402

뿌리 = Path(__file__).resolve().parent
본문경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")
씨앗 = 24001
어휘상한 = 30000
이웃수 = 16
음절폭 = 3
비트폭 = 58 * 음절폭

_캐시: dict[str, np.ndarray | None] = {}


def 음절비트(c: str):
    if c not in _캐시:
        try:
            b = encode_syllable(c)
            v = np.frombuffer(b.encode(), dtype=np.uint8) - ord("0")
            _캐시[c] = v if v.size == 58 else None
        except Exception:
            _캐시[c] = None
    return _캐시[c]


def 글몸펴기(w: str):
    한글 = [c for c in w if 음절비트(c) is not None]
    if not 한글:
        return None
    v = np.zeros(비트폭, dtype=np.uint8)
    for i, c in enumerate(한글[:음절폭]):
        v[i * 58:(i + 1) * 58] = 음절비트(c)
    return v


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


def 주(문장수: int, K: int, 빌림켬: bool = True):
    시작 = time.time()
    rng = random.Random(씨앗)
    문장들 = 코퍼스읽기(문장수)
    a1 = int(len(문장들) * 0.7)
    a2 = int(len(문장들) * 0.85)
    학습문, 조정문, 시험문 = 문장들[:a1], 문장들[a1:a2], 문장들[a2:]

    빈도 = collections.Counter()
    for s in 학습문:
        빈도.update(s)
    어휘 = [w for w, _ in 빈도.most_common(어휘상한) if 글몸펴기(w) is not None]
    번호 = {w: i for i, w in enumerate(어휘)}
    V = len(어휘)
    총빈도 = sum(빈도[w] for w in 어휘)
    P_uni = {w: 빈도[w] / 총빈도 for w in 어휘}

    C = [collections.defaultdict(collections.Counter) for _ in range(K)]
    행합 = [collections.Counter() for _ in range(K)]
    for s in 학습문:
        for j, b in enumerate(s):
            if b not in 번호:
                continue
            for d in range(1, K + 1):
                i = j - d
                if i < 0:
                    break
                a = s[i]
                if a in 번호:
                    C[d - 1][a][b] += 1
                    행합[d - 1][a] += 1
    학습초 = time.time() - 시작

    글몸행렬 = np.zeros((V, 비트폭), dtype=np.uint8)
    for w, i in 번호.items():
        글몸행렬[i] = 글몸펴기(w)
    있음1 = np.array([어휘[i] in C[0] for i in range(V)])

    역색인 = collections.defaultdict(list)
    for a, dd in C[0].items():
        for b in dd:
            역색인[b].append(a)

    _이웃캐시: dict[str, list] = {}

    def 이웃찾기(a):
        if a in _이웃캐시:
            return _이웃캐시[a]
        if a in C[0]:
            점 = collections.Counter()
            for b in C[0][a]:
                열 = 역색인[b]
                if len(열) > 2000:
                    continue
                for a2 in 열:
                    if a2 != a:
                        점[a2] += 1
            결 = [w for w, _ in 점.most_common(이웃수)]
        else:
            v = 글몸펴기(a)
            if v is None:
                결 = []
            else:
                d = (글몸행렬 != v).sum(axis=1)
                d = np.where(있음1, d, 10 ** 6)
                결 = [어휘[i] for i in np.argpartition(d, 이웃수)[:이웃수]]
        _이웃캐시[a] = 결
        return 결

    def 조건부(d, a, 후보):
        """P_d(b|a). 미본이면 빌림 분포로 대체. 없으면 None."""
        표 = C[d].get(a)
        if 표:
            n = 행합[d][a]
            return {b: 표.get(b, 0) / n for b in 후보}
        if not 빌림켬:
            return None
        이웃 = 이웃찾기(a)
        if not 이웃:
            return None
        합 = collections.Counter()
        총 = 0
        for a2 in 이웃:
            표2 = C[d].get(a2)
            if 표2:
                for b, n in 표2.items():
                    합[b] += n
                총 += 행합[d][a2]
        if 총 == 0:
            return None
        return {b: 합.get(b, 0) / 총 for b in 후보}

    def 혼합확률(문맥, 후보, λ):
        분포 = [조건부(d, a, 후보) for d, a in enumerate(문맥[:K])]
        out = {}
        for b in 후보:
            p = λ[0] * P_uni.get(b, 1e-12)
            for d, dist in enumerate(분포):
                if dist is not None:
                    p += λ[d + 1] * dist.get(b, 0.0)
            out[b] = max(p, 1e-12)
        s = sum(out.values())
        return {b: v / s for b, v in out.items()}

    def 표본만들기(문장들_, 상한):
        표 = []
        for s in 문장들_:
            for j in range(1, len(s)):
                if s[j] in 번호:
                    표.append(([s[j - 1 - d] for d in range(min(K, j))], s[j]))
        rng.shuffle(표)
        return 표[:상한]

    조정표 = 표본만들기(조정문, 3000)
    시험표 = 표본만들기(시험문, 3000)

    # ---- 학습축: λ 를 held-out 에서 EM 으로 추정 (역전파 0) --------------
    λ = np.full(K + 1, 1.0 / (K + 1))
    for _ in range(12):
        분자 = np.zeros(K + 1)
        for 문맥, 정답 in 조정표:
            분포 = [조건부(d, a, [정답]) for d, a in enumerate(문맥[:K])]
            성분 = [λ[0] * P_uni.get(정답, 1e-12)]
            for d in range(K):
                pd = 분포[d].get(정답, 0.0) if (d < len(분포) and 분포[d]) else 0.0
                성분.append(λ[d + 1] * pd)
            tot = sum(성분)
            if tot <= 0:
                continue
            for i in range(K + 1):
                분자[i] += 성분[i] / tot
        if 분자.sum() > 0:
            λ = 분자 / 분자.sum()

    # ---- 출력축: BPC + 개방형 랭킹 ---------------------------------------
    def 평가(표, λ사용):
        비트합 = 0.0
        글자합 = 0
        top1 = top10 = 0
        n = 0
        for 문맥, 정답 in 표:
            분포 = [조건부(d, a, None) for d, a in enumerate(문맥[:K])]
            점 = collections.Counter()
            for b, pu in P_uni.items():
                점[b] = λ사용[0] * pu
            for d, dist in enumerate(분포):
                if dist is None:
                    continue
                for b, v in dist.items():
                    점[b] += λ사용[d + 1] * v
            총 = sum(점.values())
            p = max(점.get(정답, 0.0) / 총, 1e-12) if 총 > 0 else 1e-12
            비트합 += -math.log2(p)
            글자합 += max(len(정답), 1)
            전순 = sorted(점.items(), key=lambda x: (-x[1], x[0]))[:10]
            top1 += int(전순 and 전순[0][0] == 정답)
            top10 += int(any(w == 정답 for w, _ in 전순))
            n += 1
        return {"BPC": round(비트합 / max(1, 글자합), 4),
                "낱말당비트": round(비트합 / max(1, n), 3),
                "top1%": round(100 * top1 / max(1, n), 2),
                "top10%": round(100 * top10 / max(1, n), 2), "n": n}

    def 조건부전체(d, a):
        return 조건부(d, a, None)

    # 조건부(.., None) 지원: 후보가 None 이면 전체 분포를 돌려준다
    본_조건부 = 조건부

    def 조건부(d, a, 후보):          # noqa: F811
        표 = C[d].get(a)
        if 표:
            n = 행합[d][a]
            if 후보 is None:
                return {b: c / n for b, c in 표.items()}
            return {b: 표.get(b, 0) / n for b in 후보}
        if not 빌림켬:
            return None
        이웃 = 이웃찾기(a)
        if not 이웃:
            return None
        합 = collections.Counter()
        총 = 0
        for a2 in 이웃:
            표2 = C[d].get(a2)
            if 표2:
                for b, n2 in 표2.items():
                    합[b] += n2
                총 += 행합[d][a2]
        if 총 == 0:
            return None
        if 후보 is None:
            return {b: c / 총 for b, c in 합.items()}
        return {b: 합.get(b, 0) / 총 for b in 후보}

    t0 = time.time()
    주결과 = 평가(시험표, λ)
    추론초 = time.time() - t0
    유니 = 평가(시험표, np.array([1.0] + [0.0] * K))

    보고 = {
        "문장": len(문장들), "어휘": V, "K": K, "빌림": 빌림켬,
        "학습파라미터수": K + 1,
        "λ": [round(float(x), 4) for x in λ],
        "학습초": round(학습초, 1),
        "추론_질의당ms": round(1000 * 추론초 / max(1, 주결과["n"]), 2),
        "주력": 주결과,
        "유니그램기준선": 유니,
        "코드SHA256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()).hexdigest().upper(),
    }
    return 보고


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    빌림 = (sys.argv[3] != "0") if len(sys.argv) > 3 else True
    보고 = 주(문장수, K, 빌림)
    (뿌리 / f"glim3_claude09_bpc_{문장수}_K{K}_{'loan' if 빌림 else 'noloan'}.json"
     ).write_text(json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    m, u = 보고["주력"], 보고["유니그램기준선"]
    print(f"문장 {보고['문장']} 어휘 {보고['어휘']} K={K} 빌림={빌림} "
          f"λ={보고['λ']} 파라미터 {보고['학습파라미터수']}개")
    print(f"  주력      BPC {m['BPC']}  낱말당 {m['낱말당비트']}비트  "
          f"top1 {m['top1%']}%  top10 {m['top10%']}%  (n={m['n']})")
    print(f"  유니그램  BPC {u['BPC']}  낱말당 {u['낱말당비트']}비트  "
          f"top1 {u['top1%']}%  top10 {u['top10%']}%")
