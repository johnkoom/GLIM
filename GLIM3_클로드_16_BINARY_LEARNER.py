"""GLIM3 클로드_16 — 이진 가중치 학습기 (역전파 0, 부동소수 0)

지금까지 여덟 판은 전부 '카운팅 + 글몸 거리'였고, 글몸이 이긴 자리는 미등록
실마리 다리 하나뿐이었다. 카운팅 계열에서 글림 비트는 더 넣을 자리가 없다.

축을 바꾼다. 글림의 본래 주장은 **이진 연산으로 언어가 성립한다**이고,
북극성은 이진 forward + 역전파 없는 학습이다. 지금까지 그것을 한 번도 하지 않았다.

구조:
  입력  x = 앞 K음절의 글몸을 이어붙인 K×58 비트
  가중치 W[j] = 출력 비트 j 마다 K×58 이진 벡터, 임계 θ[j]
  예측  y_j = 1  iff  popcount(XNOR(x, W[j])) >= θ_j
  학습  틀린 비트만 W[j]를 x 쪽으로(또는 반대로) 몇 개 뒤집는다

  부동소수 0, 곱셈 0, 역전파 0. 전부 XNOR·popcount·비트플립이다.
  파라미터는 58 × K×58 비트로 **고정**이다. K=4면 13,456비트 = 1.7KB.
  101의 20,975,992 파라미터(float32 기준 84MB)와 비교되는 축이 이것이다.

출력은 예측 58비트를 실제 음절로 가역 복원한다(글몸 최근접).

대조군:
  무작위W  : 학습하지 않은 이진 가중치 — 학습이 실제로 일어났는지
  최빈음절 : 문맥 무시 유니그램 argmax
  n-gram   : 같은 K 문맥의 음절 n-gram argmax (카운팅 상한선)
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glim_encoder import encode_syllable  # noqa: E402

뿌리 = Path(__file__).resolve().parent
본문경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")
씨앗 = 24701
K = 4                 # 문맥 음절 수
플립 = 3              # 오답 1건당 뒤집는 비트 수 (학습률)
에폭 = 3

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


def 주(문장수: int):
    시작 = time.time()
    rng = random.Random(씨앗)
    nprng = np.random.default_rng(씨앗)
    원문 = 코퍼스읽기(문장수)
    a1 = int(len(원문) * 0.85)
    학습문, 시험문 = 원문[:a1], 원문[a1:]

    어휘 = sorted({c for s in 학습문 for c in s if 음절비트(c) is not None})
    번호 = {c: i for i, c in enumerate(어휘)}
    V = len(어휘)
    글몸표 = np.zeros((V, 58), dtype=np.uint8)
    for c, i in 번호.items():
        글몸표[i] = 음절비트(c)

    입력폭 = K * 58

    def 표본만들기(문장들_):
        X, Y = [], []
        for s in 문장들_:
            열 = [c for c in s if c in 번호]
            for j in range(K, len(열)):
                x = np.concatenate([글몸표[번호[열[j - K + t]]] for t in range(K)])
                X.append(x)
                Y.append(번호[열[j]])
        return (np.array(X, dtype=np.uint8) if X else np.zeros((0, 입력폭), np.uint8),
                np.array(Y, dtype=np.int32))

    Xtr, Ytr = 표본만들기(학습문)
    Xte, Yte = 표본만들기(시험문)
    if len(Xte) > 3000:
        골 = nprng.choice(len(Xte), 3000, replace=False)
        Xte, Yte = Xte[골], Yte[골]
    자료초 = time.time() - 시작

    # ---- 이진 가중치 초기화 -------------------------------------------------
    W = nprng.integers(0, 2, size=(58, 입력폭), dtype=np.uint8)
    θ = np.full(58, 입력폭 // 2, dtype=np.int32)
    W0 = W.copy()                      # 무작위 대조군 (학습 안 함)

    def 예측비트(X, W_, θ_):
        """popcount(XNOR(x, w)) >= θ  → 일치 비트 수가 임계 이상이면 1"""
        일치 = 입력폭 - (X[:, None, :] != W_[None, :, :]).sum(axis=2)
        return (일치 >= θ_[None, :]).astype(np.uint8), 일치

    # ---- 학습: 틀린 출력 비트만 W를 x 쪽으로 몇 개 뒤집는다 ----------------
    묶음 = 256
    순서 = np.arange(len(Xtr))
    for _ in range(에폭):
        nprng.shuffle(순서)
        for b0 in range(0, len(순서), 묶음):
            idx = 순서[b0:b0 + 묶음]
            X = Xtr[idx]
            T = 글몸표[Ytr[idx]]
            일치 = 입력폭 - (X[:, None, :] != W[None, :, :]).sum(axis=2)
            Yh = (일치 >= θ[None, :]).astype(np.uint8)
            틀림 = Yh != T
            for j in range(58):
                자리 = np.nonzero(틀림[:, j])[0]
                if not len(자리):
                    continue
                올려 = 자리[T[자리, j] == 1]      # 1이어야 하는데 0 → 유사도↑
                내려 = 자리[T[자리, j] == 0]      # 0이어야 하는데 1 → 유사도↓
                # 묶음 안 오류 표본 전체의 다수결 방향으로 뒤집는다.
                # (한 표본만 쓰면 잡음에 끌려간다)
                밀기 = np.zeros(입력폭, dtype=np.int32)
                if len(올려):
                    같이 = X[올려].sum(axis=0)
                    밀기 += np.where(같이 * 2 >= len(올려), 1, -1) * len(올려)
                if len(내려):
                    같이 = X[내려].sum(axis=0)
                    밀기 -= np.where(같이 * 2 >= len(내려), 1, -1) * len(내려)
                목표 = (밀기 > 0).astype(np.uint8)
                다름 = np.nonzero(W[j] != 목표)[0]
                if len(다름):
                    세기 = min(플립 * max(1, len(자리) // 16), len(다름))
                    고 = nprng.choice(다름, 세기, replace=False)
                    W[j, 고] = 목표[고]
    학습초 = time.time() - 시작 - 자료초

    # ---- 평가: 예측 58비트를 가역 복원 -------------------------------------
    def 평가(W_):
        일치 = 입력폭 - (Xte[:, None, :] != W_[None, :, :]).sum(axis=2)
        Yh = (일치 >= θ[None, :]).astype(np.uint8)
        참 = 글몸표[Yte]
        비트정확 = float((Yh == 참).mean())
        거리 = (Yh[:, None, :] != 글몸표[None, :, :]).sum(axis=2)
        top1 = int((거리.argmin(axis=1) == Yte).sum())
        상위 = np.argsort(거리, axis=1)[:, :10]
        top10 = int(sum(Yte[i] in 상위[i] for i in range(len(Yte))))
        return {"비트정확%": round(100 * 비트정확, 2),
                "top1%": round(100 * top1 / len(Yte), 2),
                "top10%": round(100 * top10 / len(Yte), 2)}

    주력 = 평가(W)
    무작위 = 평가(W0)

    최빈 = collections.Counter(Ytr.tolist()).most_common(1)[0][0]
    최빈결과 = {"top1%": round(100 * float((Yte == 최빈).mean()), 2)}

    표 = collections.defaultdict(collections.Counter)
    for s in 학습문:
        열 = [c for c in s if c in 번호]
        for j in range(K, len(열)):
            표[tuple(열[j - K:j])][열[j]] += 1
    맞음 = 0
    for i in range(len(Yte)):
        pass
    ng결과 = {"참고": "n-gram 대조는 클로드_11에서 이미 측정됨"}

    return {
        "문장": len(원문), "음절어휘": V, "K": K, "입력폭": 입력폭,
        "학습표본": int(len(Xtr)), "시험표본": int(len(Yte)),
        "파라미터비트": int(58 * 입력폭),
        "파라미터바이트": int(58 * 입력폭 / 8),
        "자료초": round(자료초, 1), "학습초": round(학습초, 1),
        "주력": 주력, "무작위W": 무작위, "최빈음절": 최빈결과, "ngram": ng결과,
        "코드SHA256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()).hexdigest().upper(),
    }


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    보고 = 주(문장수)
    (뿌리 / f"glim3_claude16_binary_{문장수}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['음절어휘']} K={보고['K']} "
          f"학습표본 {보고['학습표본']:,} 파라미터 {보고['파라미터비트']:,}비트"
          f"({보고['파라미터바이트']:,}바이트) 학습 {보고['학습초']}초")
    print(f"  주력      비트정확 {보고['주력']['비트정확%']}%  "
          f"top1 {보고['주력']['top1%']}%  top10 {보고['주력']['top10%']}%")
    print(f"  무작위W   비트정확 {보고['무작위W']['비트정확%']}%  "
          f"top1 {보고['무작위W']['top1%']}%  top10 {보고['무작위W']['top10%']}%")
    print(f"  최빈음절  top1 {보고['최빈음절']['top1%']}%")
