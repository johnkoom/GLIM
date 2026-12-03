"""GLIM3 클로드_08 — 문맥창 언어모델

클로드_07 부검:
  개방형 top1이 0.67%였다. 실마리를 직전 낱말 하나만 봤기 때문이다.
  SimHash 압축은 희소 프로필보다 나빴다(3.42% vs 4.33%). 학습축을 못 뚫었다.

클로드_08의 가설:
  학습을 뛰어나게 만드는 것은 압축이 아니라 **문맥 폭**이다.
  직전 1낱말 -> 직전 k낱말로 넓히면 학습(무엇을 세는가)·추론(무엇으로 고르는가)·
  출력(개방형 랭킹)이 동시에 올라간다.

  각 문맥 낱말이 거리별 독립 장을 갖는다(60G 분리차선 원리).
    L_1(a,b) = 바로 앞이 a 일 때 b
    L_2(a,b) = 두 칸 앞이 a 일 때 b
    ...
  합칠 때는 거리별 PPMI를 그대로 더한다. 미본 문맥 낱말은 이웃빌림으로 메우고,
  미등록 낱말은 글몸 다리로 메운다(클로드_05/06 확정 자리).

출력은 어휘 전체 개방형 랭킹 — top1 / top10 / MRR.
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
씨앗 = 23901
어휘상한 = 30000
이웃수 = 32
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


def 주(문장수: int, K: int):
    시작 = time.time()
    rng = random.Random(씨앗)
    문장들 = 코퍼스읽기(문장수)
    분할 = int(len(문장들) * 0.8)
    학습문, 시험문 = 문장들[:분할], 문장들[분할:]

    빈도 = collections.Counter()
    for s in 학습문:
        빈도.update(s)
    어휘 = [w for w, _ in 빈도.most_common(어휘상한) if 글몸펴기(w) is not None]
    번호 = {w: i for i, w in enumerate(어휘)}
    V = len(어휘)

    # 거리별 분리 장
    C = [collections.defaultdict(collections.Counter) for _ in range(K)]
    진입 = [collections.Counter() for _ in range(K)]
    전체 = [0] * K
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
                    진입[d - 1][b] += 1
                    전체[d - 1] += 1

    프로 = []
    연결종 = 0
    for d in range(K):
        행합 = {a: sum(v.values()) for a, v in C[d].items()}
        p = {}
        for a, 이웃 in C[d].items():
            dd = {}
            for b, n in 이웃.items():
                v = math.log2(n * 전체[d] / (행합[a] * 진입[d][b]))
                if v > 0:
                    dd[b] = v
            if dd:
                p[a] = dd
                연결종 += len(dd)
        프로.append(p)
    학습초 = time.time() - 시작

    글몸행렬 = np.zeros((V, 비트폭), dtype=np.uint8)
    for w, i in 번호.items():
        글몸행렬[i] = 글몸펴기(w)
    있음1 = np.array([어휘[i] in 프로[0] for i in range(V)])

    역색인 = collections.defaultdict(list)
    for a, dd in 프로[0].items():
        for b in dd:
            역색인[b].append(a)

    def 최근접희소(a, M):
        점 = collections.Counter()
        for b, va in 프로[0].get(a, {}).items():
            열 = 역색인[b]
            if len(열) > 3000:
                continue
            for a2 in 열:
                if a2 != a:
                    점[a2] += va * 프로[0][a2][b]
        return [w for w, _ in 점.most_common(M)]

    def 글몸다리(w, M):
        v = 글몸펴기(w)
        if v is None:
            return []
        dd = (글몸행렬 != v).sum(axis=1)
        dd = np.where(있음1, dd, 10 ** 6)
        return [어휘[i] for i in np.argpartition(dd, M)[:M]]

    def 문맥점수(문맥, 빌림쓰기: bool):
        """문맥 = [가장 가까운 앞낱말, 그다음, ...] 최대 K개."""
        s = collections.Counter()
        for d, a in enumerate(문맥):
            if d >= K:
                break
            무게 = 1.0 / (d + 1)          # 가까울수록 크게
            직접 = 프로[d].get(a)
            if 직접:
                for t, v in 직접.items():
                    s[t] += 무게 * v
            elif 빌림쓰기:
                이웃 = (최근접희소(a, 이웃수) if a in 프로[0]
                        else 글몸다리(a, 이웃수))
                for a2 in 이웃:
                    src = 프로[d].get(a2)
                    if src:
                        for t, v in src.items():
                            s[t] += 무게 * v / 이웃수
        return s

    def 랭킹(s, 정답):
        if not s:
            return {"top1": 0, "top10": 0, "역순위": 0.0}
        전순 = sorted(s.items(), key=lambda x: (-x[1], x[0]))
        상10 = [w for w, _ in 전순[:10]]
        자리 = next((i for i, (w, _) in enumerate(전순) if w == 정답), None)
        return {"top1": int(전순[0][0] == 정답),
                "top10": int(정답 in 상10),
                "역순위": (1.0 / (자리 + 1)) if 자리 is not None else 0.0}

    질의 = []
    for s in 시험문:
        for j in range(1, len(s)):
            if s[j] in 번호 and 글몸펴기(s[j - 1]) is not None:
                질의.append(([s[j - 1 - d] for d in range(min(K, j))], s[j]))
    rng.shuffle(질의)
    질의 = 질의[:1200]

    팔 = (f"문맥{K}_빌림", f"문맥{K}_직접만", "문맥1_빌림", "빈도")
    누적 = {k: {"top1": 0, "top10": 0, "mrr": 0.0} for k in 팔}
    미시 = {k: [] for k in 팔}
    상위 = [w for w, _ in 빈도.most_common(10)]
    추론초 = 0.0

    for 문맥, 정답 in 질의:
        t0 = time.time()
        r_full = 랭킹(문맥점수(문맥, True), 정답)
        추론초 += time.time() - t0
        결과 = {
            f"문맥{K}_빌림": r_full,
            f"문맥{K}_직접만": 랭킹(문맥점수(문맥, False), 정답),
            "문맥1_빌림": 랭킹(문맥점수(문맥[:1], True), 정답),
            "빈도": {"top1": int(상위[0] == 정답),
                     "top10": int(정답 in 상위),
                     "역순위": (1.0 / (상위.index(정답) + 1)) if 정답 in 상위 else 0.0},
        }
        for k in 팔:
            r = 결과[k]
            누적[k]["top1"] += r["top1"]
            누적[k]["top10"] += r["top10"]
            누적[k]["mrr"] += r["역순위"]
            미시[k].append(r["top1"])

    n = max(1, len(질의))
    보고 = {
        "문장": len(문장들), "어휘": V, "질의": n, "K": K,
        "연결종": 연결종, "학습초": round(학습초, 1),
        "추론_질의당ms": round(1000 * 추론초 / n, 3),
        "개방형": {k: {"top1%": round(100 * v["top1"] / n, 2),
                       "top10%": round(100 * v["top10"] / n, 2),
                       "MRR": round(v["mrr"] / n, 4)} for k, v in 누적.items()},
    }

    주력 = f"문맥{K}_빌림"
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

    보고["top1_짝부트95%"] = {k: 구간(v) for k, v in 차이.items()}
    보고["top1_최강대조군대비95%"] = 구간(최강)
    보고["코드SHA256"] = hashlib.sha256(
        Path(__file__).resolve().read_bytes()).hexdigest().upper()
    return 보고


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    보고 = 주(문장수, K)
    (뿌리 / f"glim3_claude08_context_{문장수}_K{K}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['어휘']} 질의 {보고['질의']} K={K} "
          f"연결종 {보고['연결종']:,} 학습 {보고['학습초']}초 추론 {보고['추론_질의당ms']}ms")
    print(f"{'팔':16s} {'top1':>8s} {'top10':>8s} {'MRR':>8s}")
    for k, v in 보고["개방형"].items():
        print(f"{k:16s} {v['top1%']:7.2f}% {v['top10%']:7.2f}% {v['MRR']:8.4f}")
    print("top1 최강대조군대비 95%:", 보고["top1_최강대조군대비95%"])
