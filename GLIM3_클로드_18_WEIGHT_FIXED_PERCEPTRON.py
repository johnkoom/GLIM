"""GLIM3 클로드_18 — 무게 보존 이진 퍼셉트론

클로드_17 부검:
  점수 s(c) = popcount(XNOR(x, W[c])) = 입력폭 - |x| - |W[c]| + 2·<x,W[c]>
  x 는 모든 클래스에 공통이므로 클래스 비교를 지배하는 항은 `2·<x,W[c]> - |W[c]|` 다.
  즉 **W의 해밍 무게가 점수를 직접 깎는다.** 무게가 제각각이면 내적이 아니라
  무게 경쟁이 되어 학습이 무너진다. 초성 11.7%(최빈 21.65%)의 원인이 이것이다.

클로드_18의 유일한 변경:
  **모든 W[c]의 해밍 무게를 입력폭/2로 고정하고 학습 내내 보존한다.**
  비트를 뒤집을 때 항상 0→1 하나와 1→0 하나를 짝으로 교환한다.
  그러면 |W[c]| 가 상수가 되어 점수 비교가 순수 내적 비교가 되고,
  임계 θ 도 필요 없어진다(무리 안 argmax).

  학습 규칙 (역전파 0, 곱셈 0, 부동소수 0):
    정답인데 놓친 클래스  : <x,W> 를 올린다 — (x=1,W=0)↑ 와 (x=0,W=1)↓ 를 짝교환
    오답인데 1등한 클래스 : <x,W> 를 내린다 — (x=1,W=1)↓ 와 (x=0,W=0)↑ 를 짝교환

  파라미터는 68 × K×58 비트 고정. K=4면 15,776비트 = 1.97KB.
  데이터가 100배가 되어도 커지지 않는다 — 카운팅 계열이 메모리 벽에 막힌 것과
  다른 점이 이것이다.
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
씨앗 = 24901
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


def 주(문장수: int, K: int, 에폭: int, 교환: int):
    시작 = time.time()
    nprng = np.random.default_rng(씨앗)
    원문 = 코퍼스읽기(문장수)
    a1 = int(len(원문) * 0.85)
    학습문, 시험문 = 원문[:a1], 원문[a1:]

    어휘 = sorted({c for s in 학습문 for c in s if 분해(c) is not None})
    번호 = {c: i for i, c in enumerate(어휘)}
    글몸표 = np.zeros((len(어휘), 58), dtype=np.uint8)
    for c, i in 번호.items():
        글몸표[i] = 음절비트(c)
    입력폭 = K * 58

    def 표본(문장들_):
        X, Y = [], []
        for s in 문장들_:
            열 = [c for c in s if c in 번호]
            for j in range(K, len(열)):
                X.append(np.concatenate(
                    [글몸표[번호[열[j - K + t]]] for t in range(K)]))
                Y.append(분해(열[j]))
        return (np.array(X, dtype=np.uint8) if X else np.zeros((0, 입력폭), np.uint8),
                np.array(Y, dtype=np.int32) if Y else np.zeros((0, 3), np.int32))

    Xtr, Ytr = 표본(학습문)
    Xte, Yte = 표본(시험문)
    if len(Xte) > 4000:
        골 = nprng.choice(len(Xte), 4000, replace=False)
        Xte, Yte = Xte[골], Yte[골]
    자료초 = time.time() - 시작

    # 무게를 입력폭//2 로 고정해서 초기화
    무게 = 입력폭 // 2
    W = np.zeros((클래스수, 입력폭), dtype=np.uint8)
    for c in range(클래스수):
        W[c, nprng.choice(입력폭, 무게, replace=False)] = 1
    W0 = W.copy()

    # 클래스별 정수 편향 = 사전확률. 무게를 고정하면 사전확률을 표현할 수단이
    # 사라지므로(모든 클래스가 대등 경쟁) 최빈 기준선조차 못 넘는다.
    # 편향은 클래스당 정수 하나뿐이라 파라미터 증가는 68개다.
    편향 = np.zeros(클래스수, dtype=np.int32)
    for g, (a, b) in enumerate(무리):
        cnt = collections.Counter(Ytr[:, g].tolist())
        총 = max(1, sum(cnt.values()))
        for k in range(b - a):
            p = cnt.get(k, 0) / 총
            편향[a + k] = int(round(8 * np.log2(p + 1e-9)))

    def 내적(X, W_, b_=None):
        s = X.astype(np.int32) @ W_.T.astype(np.int32)
        return s if b_ is None else s + b_[None, :]

    def 교환밀기(c, x대표, 올리기: bool, 세기: int):
        """무게를 유지한 채 <x,W[c]> 를 올리거나 내린다."""
        w = W[c]
        if 올리기:
            켤자리 = np.nonzero((x대표 == 1) & (w == 0))[0]
            끌자리 = np.nonzero((x대표 == 0) & (w == 1))[0]
        else:
            켤자리 = np.nonzero((x대표 == 0) & (w == 0))[0]
            끌자리 = np.nonzero((x대표 == 1) & (w == 1))[0]
        n = min(세기, len(켤자리), len(끌자리))
        if n <= 0:
            return
        w[nprng.choice(켤자리, n, replace=False)] = 1
        w[nprng.choice(끌자리, n, replace=False)] = 0

    묶음 = 512
    순서 = np.arange(len(Xtr))
    for _ in range(에폭):
        nprng.shuffle(순서)
        for b0 in range(0, len(순서), 묶음):
            idx = 순서[b0:b0 + 묶음]
            X, T = Xtr[idx], Ytr[idx]
            S = 내적(X, W, 편향)
            for g, (a, b) in enumerate(무리):
                정답 = T[:, g] + a
                예측 = S[:, a:b].argmax(axis=1) + a
                틀림 = np.nonzero(정답 != 예측)[0]
                if not len(틀림):
                    continue
                for c in np.unique(np.concatenate([정답[틀림], 예측[틀림]])):
                    올림 = 틀림[정답[틀림] == c]
                    내림 = 틀림[예측[틀림] == c]
                    if len(올림) >= len(내림) and len(올림):
                        대표 = (X[올림].sum(axis=0) * 2 >= len(올림)).astype(np.uint8)
                        교환밀기(c, 대표, True, 교환)
                    elif len(내림):
                        대표 = (X[내림].sum(axis=0) * 2 >= len(내림)).astype(np.uint8)
                        교환밀기(c, 대표, False, 교환)
    학습초 = time.time() - 시작 - 자료초

    def 평가(W_):
        S = 내적(Xte, W_, 편향)
        맞 = [(S[:, a:b].argmax(axis=1) == Yte[:, g]) for g, (a, b) in enumerate(무리)]
        전부 = 맞[0] & 맞[1] & 맞[2]
        return {"초성%": round(100 * float(맞[0].mean()), 2),
                "중성%": round(100 * float(맞[1].mean()), 2),
                "종성%": round(100 * float(맞[2].mean()), 2),
                "음절top1%": round(100 * float(전부.mean()), 2)}

    주력, 무작위 = 평가(W), 평가(W0)
    최빈 = {}
    for g, 이름 in enumerate(("초성", "중성", "종성")):
        c = collections.Counter(Ytr[:, g].tolist()).most_common(1)[0][0]
        최빈[f"{이름}%"] = round(100 * float((Yte[:, g] == c).mean()), 2)
    mf = collections.Counter(map(tuple, Ytr.tolist())).most_common(1)[0][0]
    최빈["음절top1%"] = round(
        100 * float((Yte == np.array(mf)).all(axis=1).mean()), 2)

    return {
        "문장": len(원문), "음절어휘": len(어휘), "K": K, "입력폭": 입력폭,
        "에폭": 에폭, "교환": 교환, "무게고정": int(무게),
        "학습표본": int(len(Xtr)), "시험표본": int(len(Yte)),
        "파라미터비트": int(클래스수 * 입력폭),
        "파라미터바이트": int(클래스수 * 입력폭 / 8),
        "자료초": round(자료초, 1), "학습초": round(학습초, 1),
        "주력": 주력, "무작위W": 무작위, "최빈": 최빈,
        "코드SHA256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()).hexdigest().upper(),
    }


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    에폭 = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    교환 = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    보고 = 주(문장수, K, 에폭, 교환)
    (뿌리 / f"glim3_claude18_wfix_{문장수}_K{K}_e{에폭}_x{교환}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['음절어휘']} K={K} 에폭 {에폭} 교환 {교환} "
          f"파라미터 {보고['파라미터바이트']:,}바이트 학습 {보고['학습초']}초")
    for 이름, r in (("주력", 보고["주력"]), ("무작위W", 보고["무작위W"]),
                    ("최빈", 보고["최빈"])):
        print(f"  {이름:8s} 초성 {r['초성%']:>6}%  중성 {r['중성%']:>6}%  "
              f"종성 {r['종성%']:>6}%  음절top1 {r['음절top1%']:>6}%")
