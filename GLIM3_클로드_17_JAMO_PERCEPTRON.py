"""GLIM3 클로드_17 — 자모 이진 퍼셉트론 (역전파 0, 부동소수 0, 유효음절 보장)

클로드_16 부검:
  58비트를 독립으로 예측하니 비트정확 80.09%까지 올라갔지만 top1이 0.83%였다.
  58비트 조합 중 유효 음절은 극히 일부라, 비트를 따로 맞혀서는 글자가 안 된다.

클로드_17:
  글몸의 가역 분해를 출력 구조에 그대로 쓴다. 58비트를 따로 맞히지 않고
  **초성 19 / 중성 21 / 종성 28 세 무리에서 각각 하나씩 고른다.**
  세 값이 정해지면 음절은 정확히 하나로 복원된다 — 유효 음절이 구조적으로 보장된다.

  입력   x = 앞 K음절 글몸 이어붙임 (K×58 비트)
  가중치 W[c] = 클래스 c 마다 K×58 이진 벡터   (c = 초19+중21+종28 = 68개)
  점수   s(c) = popcount(XNOR(x, W[c]))
  예측   무리마다 argmax
  학습   정답 클래스는 x 쪽으로, 오답 1등은 x 반대쪽으로 비트를 몇 개 뒤집는다
         (다중분류 퍼셉트론의 이진판 — 곱셈도 기울기도 없다)

  파라미터 68 × K×58 비트 고정. K=4면 15,776비트 = 1.97KB.
  101의 20,975,992 파라미터와 비교되는 축이 이것이다.

대조군: 무작위W(학습 안 함) / 최빈음절 / 무리별 최빈자모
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
씨앗 = 24801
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


def 주(문장수: int, K: int, 에폭: int, 플립: int):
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

    W = nprng.integers(0, 2, size=(클래스수, 입력폭), dtype=np.uint8)
    W0 = W.copy()

    def 점수(X, W_):
        return 입력폭 - (X[:, None, :] != W_[None, :, :]).sum(axis=2)

    묶음 = 512
    순서 = np.arange(len(Xtr))
    for _ in range(에폭):
        nprng.shuffle(순서)
        for b0 in range(0, len(순서), 묶음):
            idx = 순서[b0:b0 + 묶음]
            X, T = Xtr[idx], Ytr[idx]
            S = 점수(X, W)
            for g, (a, b) in enumerate(무리):
                정답 = T[:, g] + a
                예측 = S[:, a:b].argmax(axis=1) + a
                틀림 = np.nonzero(정답 != 예측)[0]
                if not len(틀림):
                    continue
                for c in np.unique(np.concatenate([정답[틀림], 예측[틀림]])):
                    올림 = 틀림[정답[틀림] == c]     # 이 클래스가 정답인데 놓침
                    내림 = 틀림[예측[틀림] == c]     # 이 클래스가 오답인데 1등
                    밀기 = np.zeros(입력폭, dtype=np.int32)
                    if len(올림):
                        s = X[올림].sum(axis=0)
                        밀기 += np.where(s * 2 >= len(올림), 1, -1) * len(올림)
                    if len(내림):
                        s = X[내림].sum(axis=0)
                        밀기 -= np.where(s * 2 >= len(내림), 1, -1) * len(내림)
                    목표 = (밀기 > 0).astype(np.uint8)
                    다름 = np.nonzero(W[c] != 목표)[0]
                    if len(다름):
                        세기 = min(플립 * max(1, (len(올림) + len(내림)) // 16),
                                   len(다름))
                        고 = nprng.choice(다름, 세기, replace=False)
                        W[c, 고] = 목표[고]
    학습초 = time.time() - 시작 - 자료초

    def 평가(W_):
        S = 점수(Xte, W_)
        맞 = []
        for g, (a, b) in enumerate(무리):
            맞.append((S[:, a:b].argmax(axis=1) == Yte[:, g]))
        전부 = 맞[0] & 맞[1] & 맞[2]
        return {"초성%": round(100 * float(맞[0].mean()), 2),
                "중성%": round(100 * float(맞[1].mean()), 2),
                "종성%": round(100 * float(맞[2].mean()), 2),
                "음절top1%": round(100 * float(전부.mean()), 2)}

    주력, 무작위 = 평가(W), 평가(W0)
    최빈자모 = {}
    for g, 이름 in enumerate(("초성", "중성", "종성")):
        c = collections.Counter(Ytr[:, g].tolist()).most_common(1)[0][0]
        최빈자모[f"{이름}%"] = round(100 * float((Yte[:, g] == c).mean()), 2)
    최빈음절 = collections.Counter(map(tuple, Ytr.tolist())).most_common(1)[0][0]
    최빈자모["음절top1%"] = round(
        100 * float((Yte == np.array(최빈음절)).all(axis=1).mean()), 2)

    return {
        "문장": len(원문), "음절어휘": len(어휘), "K": K, "입력폭": 입력폭,
        "에폭": 에폭, "플립": 플립,
        "학습표본": int(len(Xtr)), "시험표본": int(len(Yte)),
        "파라미터비트": int(클래스수 * 입력폭),
        "파라미터바이트": int(클래스수 * 입력폭 / 8),
        "자료초": round(자료초, 1), "학습초": round(학습초, 1),
        "주력": 주력, "무작위W": 무작위, "최빈": 최빈자모,
        "코드SHA256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()).hexdigest().upper(),
    }


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    에폭 = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    플립 = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    보고 = 주(문장수, K, 에폭, 플립)
    (뿌리 / f"glim3_claude17_perceptron_{문장수}_K{K}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['음절어휘']} K={K} 에폭 {에폭} "
          f"학습표본 {보고['학습표본']:,} "
          f"파라미터 {보고['파라미터비트']:,}비트({보고['파라미터바이트']:,}바이트) "
          f"학습 {보고['학습초']}초")
    for 이름, r in (("주력", 보고["주력"]), ("무작위W", 보고["무작위W"]),
                    ("최빈", 보고["최빈"])):
        print(f"  {이름:8s} 초성 {r.get('초성%'):>6}%  중성 {r.get('중성%'):>6}%  "
              f"종성 {r.get('종성%'):>6}%  음절top1 {r.get('음절top1%'):>6}%")
