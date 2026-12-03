"""GLIM3 클로드_19 — 이진 LVQ (클래스당 여러 프로토타입)

클로드_18 부검:
  편향(사전확률)만 넣으면 무작위 W로도 최빈 기준선이 재현됐다(21.77/18.55/50.7).
  그런데 **학습한 W가 그것을 훼손했다**(11.3/11.35/30.25).
  원인은 배치 다수결이다. 오류 표본들의 비트 다수결로 프로토타입을 밀면
  클래스마다 '평균 문맥'으로 수렴해 변별력이 사라진다.
  클래스당 이진 벡터 하나로는 다양한 문맥을 못 덮는다.

클로드_19:
  클래스마다 프로토타입을 P개 둔다. 점수는 그중 최대값이다.

    s(c) = max_p  <x, W[c,p]>  +  편향[c]

  학습은 LVQ 방식이다 — 틀렸을 때만, **가장 가까운 프로토타입 하나만** 움직인다.
    정답 클래스  : 승자 프로토타입을 x 쪽으로 (무게 보존 짝교환)
    오답 1등     : 승자 프로토타입을 x 반대쪽으로
  평균으로 뭉개지지 않고 문맥 무리마다 다른 프로토타입이 자리잡는다.

  파라미터 68 × P × K×58 비트. P=16, K=4면 252,416비트 = 30.8KB.
  101의 20,975,992 파라미터(float32 84MB) 대비 2,700배 작고,
  데이터가 늘어도 커지지 않는다.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glim_encoder import encode_syllable  # noqa: E402

뿌리 = Path(__file__).resolve().parent
본문경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")
씨앗 = 25001
내적배율 = 1.0
가0, 초수, 중수, 종수 = 0xAC00, 19, 21, 28
무리 = [(0, 초수), (초수, 초수 + 중수), (초수 + 중수, 초수 + 중수 + 종수)]
클래스수 = 초수 + 중수 + 종수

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


def 분해(c: str):
    k = ord(c) - 가0 if len(c) == 1 else -1
    if not (0 <= k < 초수 * 중수 * 종수):
        return None
    return k // (종수 * 중수), (k // 종수) % 중수, k % 종수


def 코퍼스읽기(문장수: int):
    문장들 = []
    with io.open(본문경로, encoding="utf-8", errors="ignore") as f:
        for 줄 in f:
            줄 = 줄.strip()
            if len(줄) < 10:
                continue
            문장들.append(줄)
            if len(문장들) >= 문장수:
                break
    return 문장들


def 주(문장수: int, K: int, P: int, 에폭: int, 교환: int, 표본상한: int):
    시작 = time.time()
    rng = np.random.default_rng(씨앗)
    원문 = 코퍼스읽기(문장수)
    a1 = int(len(원문) * 0.85)
    학습문, 시험문 = 원문[:a1], 원문[a1:]

    어휘 = sorted({c for s in 학습문 for c in s if 분해(c) is not None})
    번호 = {c: i for i, c in enumerate(어휘)}
    글몸표 = np.zeros((len(어휘), 58), dtype=np.uint8)
    for c, i in 번호.items():
        글몸표[i] = 음절비트(c)
    입력폭 = K * 58

    def 표본(문장들_, 상한):
        X, Y = [], []
        for s in 문장들_:
            열 = [c for c in s if c in 번호]
            for j in range(K, len(열)):
                X.append(np.concatenate(
                    [글몸표[번호[열[j - K + t]]] for t in range(K)]))
                Y.append(분해(열[j]))
                if len(X) >= 상한:
                    break
            if len(X) >= 상한:
                break
        return (np.array(X, dtype=np.uint8), np.array(Y, dtype=np.int32))

    Xtr, Ytr = 표본(학습문, 표본상한)
    Xte, Yte = 표본(시험문, 4000)
    자료초 = time.time() - 시작

    무게 = 입력폭 // 2
    W = np.zeros((클래스수, P, 입력폭), dtype=np.uint8)
    for c in range(클래스수):
        for p in range(P):
            W[c, p, rng.choice(입력폭, 무게, replace=False)] = 1
    W0 = W.copy()

    편향 = np.zeros(클래스수, dtype=np.int32)
    for g, (a, b) in enumerate(무리):
        cnt = collections.Counter(Ytr[:, g].tolist())
        총 = max(1, sum(cnt.values()))
        for k in range(b - a):
            편향[a + k] = int(round(12 * np.log2(cnt.get(k, 0) / 총 + 1e-9)))

    def 점수(X, W_, 배율=None):
        """(표본, 클래스) 최대 프로토타입 점수 + 편향, 그리고 승자 프로토타입.

        내적 항은 클래스별 기대값을 뺀 뒤 배율을 곱한다. 배율이 작으면 편향(사전확률)이
        지배하므로 **학습이 해로워도 최빈 기준선 아래로 내려가지 않는다**.
        LVQ 가 희귀 클래스를 과대 예측하며 기준선을 깎던 문제를 구조로 막는다."""
        평 = W_.reshape(클래스수 * P, 입력폭)
        s = X.astype(np.int32) @ 평.T.astype(np.int32)
        s = s.reshape(len(X), 클래스수, P)
        승 = s.argmax(axis=2)
        최 = s.max(axis=2).astype(np.float64)
        최 = 최 - 최.mean(axis=1, keepdims=True)
        α = 배율 if 배율 is not None else 내적배율
        return α * 최 + 편향[None, :].astype(np.float64), 승

    def 짝교환(c, p, x, 올리기, 세기):
        w = W[c, p]
        if 올리기:
            켤 = np.nonzero((x == 1) & (w == 0))[0]
            끌 = np.nonzero((x == 0) & (w == 1))[0]
        else:
            켤 = np.nonzero((x == 0) & (w == 0))[0]
            끌 = np.nonzero((x == 1) & (w == 1))[0]
        n = min(세기, len(켤), len(끌))
        if n <= 0:
            return
        w[rng.choice(켤, n, replace=False)] = 1
        w[rng.choice(끌, n, replace=False)] = 0

    묶음 = 256
    순서 = np.arange(len(Xtr))
    for _ in range(에폭):
        rng.shuffle(순서)
        for b0 in range(0, len(순서), 묶음):
            idx = 순서[b0:b0 + 묶음]
            X, T = Xtr[idx], Ytr[idx]
            S, 승 = 점수(X, W)
            for g, (a, b) in enumerate(무리):
                정답 = T[:, g] + a
                예측 = S[:, a:b].argmax(axis=1) + a
                틀림 = np.nonzero(정답 != 예측)[0]
                for i in 틀림:            # 표본별 갱신 — 평균으로 뭉개지 않는다
                    x = X[i]
                    c1 = 정답[i]
                    짝교환(c1, 승[i, c1], x, True, 교환)
                    c2 = 예측[i]
                    짝교환(c2, 승[i, c2], x, False, 교환)
    학습초 = time.time() - 시작 - 자료초

    def 평가(W_):
        S, _ = 점수(Xte, W_)
        맞 = [(S[:, a:b].argmax(axis=1) == Yte[:, g]) for g, (a, b) in enumerate(무리)]
        전부 = 맞[0] & 맞[1] & 맞[2]
        return {"초성%": round(100 * float(맞[0].mean()), 2),
                "중성%": round(100 * float(맞[1].mean()), 2),
                "종성%": round(100 * float(맞[2].mean()), 2),
                "음절top1%": round(100 * float(전부.mean()), 2)}

    # 내적 배율을 시험 전에 고정하지 않고 여러 값에서 잰다(어느 스케일에서
    # 학습이 실제로 도움이 되는지 보기 위함).
    배율표 = {}
    for α in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
        S, _ = 점수(Xte, W, α)
        맞 = [(S[:, a:b].argmax(axis=1) == Yte[:, g])
              for g, (a, b) in enumerate(무리)]
        배율표[str(α)] = {
            "초성%": round(100 * float(맞[0].mean()), 2),
            "중성%": round(100 * float(맞[1].mean()), 2),
            "종성%": round(100 * float(맞[2].mean()), 2),
            "음절top1%": round(100 * float((맞[0] & 맞[1] & 맞[2]).mean()), 2)}

    주력, 무작위 = 평가(W), 평가(W0)
    최빈 = {}
    for g, 이름 in enumerate(("초성", "중성", "종성")):
        c = collections.Counter(Ytr[:, g].tolist()).most_common(1)[0][0]
        최빈[f"{이름}%"] = round(100 * float((Yte[:, g] == c).mean()), 2)
    mf = collections.Counter(map(tuple, Ytr.tolist())).most_common(1)[0][0]
    최빈["음절top1%"] = round(
        100 * float((Yte == np.array(mf)).all(axis=1).mean()), 2)

    return {
        "문장": len(원문), "음절어휘": len(어휘), "K": K, "P": P,
        "에폭": 에폭, "교환": 교환,
        "학습표본": int(len(Xtr)), "시험표본": int(len(Yte)),
        "파라미터비트": int(클래스수 * P * 입력폭),
        "파라미터KB": round(클래스수 * P * 입력폭 / 8 / 1024, 1),
        "자료초": round(자료초, 1), "학습초": round(학습초, 1),
        "주력": 주력, "무작위W": 무작위, "최빈": 최빈, "배율표": 배율표,
        "코드SHA256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()).hexdigest().upper(),
    }


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    P = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    에폭 = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    교환 = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    상한 = int(sys.argv[6]) if len(sys.argv) > 6 else 120000
    보고 = 주(문장수, K, P, 에폭, 교환, 상한)
    (뿌리 / f"glim3_claude19_lvq_{문장수}_K{K}_P{P}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} K={K} P={P} 에폭 {에폭} 교환 {교환} "
          f"학습표본 {보고['학습표본']:,} 파라미터 {보고['파라미터KB']}KB "
          f"학습 {보고['학습초']}초")
    for 이름, r in (("주력", 보고["주력"]), ("무작위W", 보고["무작위W"]),
                    ("최빈", 보고["최빈"])):
        print(f"  {이름:8s} 초성 {r['초성%']:>6}%  중성 {r['중성%']:>6}%  "
              f"종성 {r['종성%']:>6}%  음절top1 {r['음절top1%']:>6}%")
