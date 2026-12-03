"""GLIM3 클로드_07 — 이진 서명 학습기 + 개방형 출력

클로드_06의 한계 셋을 동시에 친다.
  학습: 프로필 198만 종을 통째로 들고 있었다(기억이지 학습이 아니다).
        -> 고정 D비트 이진 서명으로 접는다. 저장이 어휘 크기에만 비례한다.
  추론: 희소 사전 조회였다. -> XNOR + popcount 한 방.
  출력: 8지선다 선택만 했다. -> 어휘 전체에서 다음 낱말을 고른다(개방형).
        top-1 / top-10 / MRR 로 잰다.

압축이 죽었던 판(221B 512칸)과 다른 점:
  221B는 raw count를 압축했다. 허브가 살아있는 채로 접으면 허브가 모든 칸을
  오염시킨다. 여기서는 PPMI로 허브를 먼저 뺀 뒤 접는다.

글림 자리는 클로드_05/06에서 확정된 그대로 — 미등록 실마리를 등록어에 잇는
다리로만 쓴다. 등록어끼리의 의미 좌표로는 쓰지 않는다(클로드_03이 기각).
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
씨앗 = 23801
어휘상한 = 30000
이웃수 = 32
서명폭 = 512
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


def 주(문장수: int):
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
    연결종 = 0
    for a, 이웃 in C.items():
        d = {}
        for b, n in 이웃.items():
            v = math.log2(n * 전체 / (행합[a] * 진입[b]))
            if v > 0:
                d[b] = v
        if d:
            프로[a] = d
            연결종 += len(d)

    # ---- 학습축: PPMI 프로필 -> 고정 서명폭 이진 서명 --------------------
    프로젝 = np.random.default_rng(씨앗).normal(size=(V, 서명폭)).astype(np.float32)
    서명 = np.zeros((V, 서명폭), dtype=np.uint8)
    for a, d in 프로.items():
        idx = np.fromiter((번호[b] for b in d), dtype=np.int64, count=len(d))
        w = np.fromiter(d.values(), dtype=np.float32, count=len(d))
        서명[번호[a]] = (w @ 프로젝[idx]) > 0
    서명있음 = np.zeros(V, dtype=bool)
    for a in 프로:
        서명있음[번호[a]] = True
    학습초 = time.time() - 시작

    글몸행렬 = np.zeros((V, 비트폭), dtype=np.uint8)
    for w, i in 번호.items():
        글몸행렬[i] = 글몸펴기(w)

    역색인 = collections.defaultdict(list)
    for a, d in 프로.items():
        for b in d:
            역색인[b].append(a)

    def 최근접서명(a, M):
        ia = 번호[a]
        d = (서명 != 서명[ia]).sum(axis=1)
        d = np.where(서명있음, d, 10 ** 6)
        d[ia] = 10 ** 6
        return [어휘[i] for i in np.argpartition(d, M)[:M]]

    def 최근접희소(a, M):
        점 = collections.Counter()
        for b, va in 프로.get(a, {}).items():
            열 = 역색인[b]
            if len(열) > 3000:
                continue
            for a2 in 열:
                if a2 != a:
                    점[a2] += va * 프로[a2][b]
        return [w for w, _ in 점.most_common(M)]

    def 글몸다리(w, M):
        v = 글몸펴기(w)
        if v is None:
            return []
        d = (글몸행렬 != v).sum(axis=1)
        d = np.where(서명있음, d, 10 ** 6)
        return [어휘[i] for i in np.argpartition(d, M)[:M]]

    def 랭킹(이웃들, 정답):
        """어휘 전체에서 다음 낱말 순위 — 개방형 출력."""
        s = collections.Counter()
        for a2 in 이웃들:
            for t, v in 프로[a2].items():
                s[t] += v
        if not s:
            return None
        순 = [w for w, _ in s.most_common(10)]
        전순 = sorted(s.items(), key=lambda x: (-x[1], x[0]))
        자리 = next((i for i, (w, _) in enumerate(전순) if w == 정답), None)
        return {"top1": int(순[0] == 정답),
                "top10": int(정답 in 순),
                "역순위": (1.0 / (자리 + 1)) if 자리 is not None else 0.0}

    본쌍 = {(a, b) for a in C for b in C[a]}
    질의 = []
    for s in 시험문:
        for a, b in zip(s, s[1:]):
            if b not in 번호 or 글몸펴기(a) is None:
                continue
            등록 = a in 프로
            if 등록 and (a, b) in 본쌍:
                continue
            질의.append((a, b, 등록))
    rng.shuffle(질의)
    질의 = 질의[:1200]

    팔 = ("서명학습기", "희소프로필", "빈도", "무작위이웃")
    누적 = {k: {"top1": 0, "top10": 0, "mrr": 0.0, "n": 0} for k in 팔}
    미시 = {k: [] for k in 팔}
    상위빈도 = [w for w, _ in 빈도.most_common(10)]
    프로키 = list(프로)
    등록수 = 미등록수 = 0
    추론초 = 0.0

    for a, b, 등록 in 질의:
        if 등록:
            등록수 += 1
        else:
            미등록수 += 1
        t0 = time.time()
        이웃S = 최근접서명(a, 이웃수) if 등록 else 글몸다리(a, 이웃수)
        추론초 += time.time() - t0
        이웃H = 최근접희소(a, 이웃수) if 등록 else 글몸다리(a, 이웃수)

        결과 = {
            "서명학습기": 랭킹(이웃S, b),
            "희소프로필": 랭킹(이웃H, b),
            "무작위이웃": 랭킹(rng.sample(프로키, 이웃수), b),
            "빈도": {"top1": int(상위빈도[0] == b),
                     "top10": int(b in 상위빈도),
                     "역순위": (1.0 / (상위빈도.index(b) + 1)) if b in 상위빈도 else 0.0},
        }
        for k in 팔:
            r = 결과[k]
            누적[k]["n"] += 1
            if r:
                누적[k]["top1"] += r["top1"]
                누적[k]["top10"] += r["top10"]
                누적[k]["mrr"] += r["역순위"]
            미시[k].append(r["top10"] if r else 0)

    n = max(1, len(미시["서명학습기"]))
    보고 = {
        "문장": len(문장들), "어휘": V, "질의": n,
        "등록": 등록수, "미등록": 미등록수,
        "연결종": 연결종, "서명폭": 서명폭,
        "저장_희소프로필_항목": 연결종,
        "저장_서명_비트": V * 서명폭,
        "압축배율": round(연결종 * 32 / (V * 서명폭), 1),
        "학습초": round(학습초, 1),
        "추론_질의당ms": round(1000 * 추론초 / n, 3),
        "개방형": {k: {"top1%": round(100 * v["top1"] / v["n"], 2),
                       "top10%": round(100 * v["top10"] / v["n"], 2),
                       "MRR": round(v["mrr"] / v["n"], 4)}
                   for k, v in 누적.items()},
    }

    주력 = "서명학습기"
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

    보고["top10_짝부트95%"] = {k: 구간(v) for k, v in 차이.items()}
    보고["top10_최강대조군대비95%"] = 구간(최강)
    보고["코드SHA256"] = hashlib.sha256(
        Path(__file__).resolve().read_bytes()).hexdigest().upper()
    return 보고


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    보고 = 주(문장수)
    (뿌리 / f"glim3_claude07_signature_{문장수}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['어휘']} 질의 {보고['질의']} "
          f"(등록 {보고['등록']} / 미등록 {보고['미등록']})")
    print(f"저장: 희소 {보고['저장_희소프로필_항목']:,}항목 vs 서명 {보고['저장_서명_비트']:,}비트 "
          f"= {보고['압축배율']}배 압축 / 학습 {보고['학습초']}초 / 추론 {보고['추론_질의당ms']}ms")
    print(f"{'팔':12s} {'top1':>8s} {'top10':>8s} {'MRR':>8s}")
    for k, v in 보고["개방형"].items():
        print(f"{k:12s} {v['top1%']:7.2f}% {v['top10%']:7.2f}% {v['MRR']:8.4f}")
    print("top10 최강대조군대비 95%:", 보고["top10_최강대조군대비95%"])
