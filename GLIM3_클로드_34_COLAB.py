# -*- coding: utf-8 -*-
"""GLIM3 클로드_34 — 코랩 고램판 (복붙 한 셀)

=====================  왜 코랩인가  =====================
로컬(15.9GB, 코덱스와 공유) 한계는 학습 2M 문장이었다. 그 지점까지 데이터 곡선이
**꺾이지 않았다**. 고정 시험지 기준:

    300k 69.83%  →  900k 72.83%  →  1.8M 75.92%  →  2M 76.75%

이 판이 코랩에서 답하는 것 둘:
  (A) 곡선이 어디서 꺾이는가 — 학습 2M ~ 10M 스윕
  (B) 글몸 다리가 큰 규모에서도 문자열 접두를 이기는가 — 글림 고유 기여의 생사

(B)가 이 판의 본론이다. 로컬 20만 문장 예비측정에서
    미등록 구간: 글몸 68.58% / 접두 65.27% / 버림 68.36%
    글몸−접두 95% [1.11, 5.53]  (유의)
    글몸−버림 95% [-1.55, 1.99] (차이 없음)
즉 **글림 고유성은 살아있지만 실용 이득은 긴 문맥이 삼킨다.** 규모를 키우면
어휘가 커져 미등록 자리는 줄고, 데이터가 커져 다리 품질은 오른다. 두 힘이
반대 방향이라 실측 없이는 모른다.

=====================  과제 정의  =====================
학습에서 직접 인접한 적이 **없는** 자리의 낱말을 8지선다로 고른다.
오답은 정답의 빈도 순위 ±60 인접에서 뽑아 빈도·진입차수 신호를 무력화한다.
우연선 12.5%. 시험 문장은 파일 안 고정 구간이라 학습 크기를 바꿔도 같은 시험지다.

=====================  알고리즘  =====================
  SPPMI(창 W, 거리가중 1/t) → 절단 SVD d차원 → L, R
  점수(b) = β·<Σ_t L[좌_t]/t, R[b]> + (1−β)·<L[b], Σ_t R[우_t]/t>
  + 음절 n-gram 표면 연쇄 재순위 (다른 층위 신호)
  + 미등록 실마리는 글몸 최근접 등록어 평균으로 대체 (글림 다리)

학습 파라미터는 β와 재순위 가중 w 둘뿐이며 held-out 조정 구간에서 고른다.

=====================  코랩 사용법  =====================
1) 런타임 → 런타임 유형 변경 → **고용량 RAM** (GPU 불필요, SVD는 CPU)
2) 코퍼스를 드라이브에 올리고 아래 본문경로를 맞춘다
3) 이 셀 전체를 복붙해 실행. 결과는 화면 + JSON 두 곳에 남는다
"""
import collections
import gc
import io
import json
import math
import os
import random
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

# ==========================  설정  ==========================
try:
    from google.colab import drive  # type: ignore
    if not os.path.exists("/content/drive"):
        drive.mount("/content/drive")
    저장뿌리 = "/content/drive/MyDrive"
    후보경로 = [
        # 기존 GLIM 코랩 스크립트들이 쓰던 자리 (GLIM2_01~07, 104fi/110b/114d 번들)
        "/content/drive/MyDrive/korean_corpus.txt",
        "/content/drive/MyDrive/glim_j25_lm_bulk_append.txt",
        "/content/drive/MyDrive/GLIM/korean_corpus.txt",
        "/content/drive/MyDrive/GLIM/glim_j25_lm_bulk_append.txt",
    ]
except Exception:
    저장뿌리 = "."
    후보경로 = [r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt"]

본문경로 = next((p for p in 후보경로 if os.path.exists(p)), None)
if 본문경로 is None:
    raise SystemExit("코퍼스를 못 찾음. 후보:\n  " + "\n  ".join(후보경로))
print(f"코퍼스: {본문경로} ({os.path.getsize(본문경로)/2**30:.2f} GB)")

# 주의: 로컬 사다리(2M 76.75%)는 J25 append 로 만들었다. 드라이브의
# korean_corpus.txt 가 같은 파일이라는 보장이 없다. 다르면 절대값을 로컬과
# 맞대지 말고, 이 판 안에서 팔끼리(글몸/접두/버림) 비교만 쓸 것.

학습스윕 = None        # None 이면 코퍼스 총 문장 수에서 자동 결정
W = 5                 # 공기 창
시프트 = 5.0          # SPPMI shift
d = 512               # SVD 차원 (로컬 최적점)
K = 32                # 문맥 폭
V상한 = 80000         # 어휘 (코랩 램이면 8만까지 여유)
음절문장 = 900000     # 표면 연쇄 모델용 문장 수
다리수 = 16
음절폭 = 3
비트폭 = 58 * 음절폭
후보수 = 8
창 = 60
좌우비 = (0.3, 0.4, 0.5, 0.6)
음N = 5
씨앗 = 26301
시험시작 = None       # 아래에서 총 문장 수를 세어 파일 끝쪽으로 자동 배치
시험문장수 = 300000
질의상한 = 3000

# ================  글몸 인코더 (자립 구현)  ================
# glim_encoder.py 를 코랩에 안 올려도 되도록 필요한 부분만 옮겼다.
_가0, _초수, _중수, _종수 = 0xAC00, 19, 21, 28
_초성목록 = list("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
_중성목록 = list("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
_종성목록 = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
_자음비트 = {c: i + 1 for i, c in enumerate(
    "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎㄳㄵㄶㄺㄻㄼㄽㄾㄿㅀㅄ")}
_모음비트 = {c: i + 1 for i, c in enumerate(_중성목록)}
_음절캐시 = {}


def 음절비트(c):
    """음절 -> 58비트. 초성 21 / 중성 14 / 종성 23 자리로 나눈다.

    주의: 이것은 `glim_encoder.py` 의 **재현이 아니라 근사**다. 코랩에 파일을
    안 올려도 돌게 하려고 여기 옮겨 담았고, 슬롯 폭과 자모 단위 분리는 같지만
    자모→비트 대응은 원본과 다를 수 있다. 이 판이 재는 것은 '글몸 좌표가
    문자열 접두를 이기는가'이고 그 성질은 슬롯 분리에서 나오므로 비교는 유효하다.
    다만 로컬 원본 인코더 결과와 절대값을 직접 맞대지는 말 것.
    (로컬 20만 예비: 원본 인코더로 글몸 68.67% / 접두 67.58%,
     이 근사 인코더로 글몸 64.40% / 접두 63.80% — 방향 일치, 절대값 불일치)
    """
    v = _음절캐시.get(c)
    if v is not None or c in _음절캐시:
        return v
    k = ord(c) - _가0 if len(c) == 1 else -1
    if not (0 <= k < _초수 * _중수 * _종수):
        _음절캐시[c] = None
        return None
    초, 중, 종 = k // (_종수 * _중수), (k // _종수) % _중수, k % _종수
    b = np.zeros(58, dtype=np.uint8)
    for pos, val, 폭 in ((0, _자음비트.get(_초성목록[초], 0), 21),
                         (21, _모음비트.get(_중성목록[중], 0), 14),
                         (35, _자음비트.get(_종성목록[종], 0), 23)):
        for i in range(폭):
            if val & (1 << i):
                b[pos + i] = 1
    _음절캐시[c] = b
    return b


def 글몸펴기(w):
    한 = [c for c in w if 음절비트(c) is not None]
    if not 한:
        return None
    v = np.zeros(비트폭, dtype=np.uint8)
    for i, c in enumerate(한[:음절폭]):
        v[i * 58:(i + 1) * 58] = 음절비트(c)
    return v


def 문장흐름(문장수):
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


# ---- 코퍼스 총 문장 수를 먼저 센다 -----------------------------------
# 이 한 걸음을 건너뛰어 시험 구간을 파일 밖(1,200만 번째 문장)에 잡았다가
# 질의 0으로 11분을 날렸다. 크기는 파일마다 다르니 반드시 재고 시작한다.
_t = time.time()
총문장 = 0
with io.open(본문경로, encoding="utf-8", errors="ignore") as _f:
    for _줄 in _f:
        if len(_줄.strip()) >= 10:
            총문장 += 1
print(f"총 문장 {총문장:,} ({time.time()-_t:.0f}s)")

if 시험시작 is None:
    시험문장수 = min(시험문장수, max(50000, 총문장 // 10))
    시험시작 = 총문장 - 시험문장수
if 학습스윕 is None:
    _최대 = 시험시작                      # 시험 구간과 절대 겹치지 않는다
    학습스윕 = sorted({int(_최대 * r) for r in (0.15, 0.35, 0.6, 1.0)})
print(f"학습 스윕 {['{:,}'.format(x) for x in 학습스윕]} / "
      f"시험 구간 {시험시작:,}~{시험시작+시험문장수:,}")


def 한판(문장수):
    시작 = time.time()
    rng = random.Random(씨앗)

    빈도 = collections.Counter()
    끝음절 = collections.Counter()
    for s in 문장흐름(문장수):
        for w in s:
            if w:
                끝음절[w[-1]] += 1
    꼬리 = {c for c, _ in 끝음절.most_common(40)}
    del 끝음절

    def 어간(w):
        return w[:-1] if len(w) >= 2 and w[-1] in 꼬리 else w

    a1 = min(문장수, 시험시작)
    for s in 문장흐름(a1):
        for w in s:
            빈도[어간(w)] += 1
    어휘 = [w for w, _ in 빈도.most_common(V상한)]
    번호 = {w: i for i, w in enumerate(어휘)}
    V = len(어휘)
    print(f"  [1패스] 어휘 {V:,} / {time.time()-시작:.0f}s", flush=True)

    t0 = time.time()
    공기 = collections.Counter()
    직접앞 = set()
    for s원 in 문장흐름(a1):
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
    print(f"  [2패스] 공기쌍 {len(공기):,} / {time.time()-t0:.0f}s", flush=True)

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
    print(f"  [SVD] 항목 {항목수:,} / {time.time()-t1:.0f}s", flush=True)

    t2 = time.time()
    음표 = [collections.defaultdict(collections.Counter) for _ in range(음N)]
    for s원 in 문장흐름(min(음절문장, a1)):
        열c = [c if c != " " else "␣" for c in " ".join(s원)]
        for j, x in enumerate(열c):
            for o in range(음N):
                if j - o < 0:
                    break
                음표[o][tuple(열c[j - o:j])][x] += 1
    음합 = [{h: sum(v.values()) for h, v in 음표[o].items()} for o in range(음N)]
    음기호 = max(1, len(음표[0][()]))

    def 음확률(h, c):
        o = len(h)
        if o == 0:
            표0 = 음표[0][()]
            n0 = 음합[0][()]
            return max(표0.get(c, 0) - .75, 0) / n0 + .75 * len(표0) / n0 / 음기호
        하위 = 음확률(h[1:], c)
        표o = 음표[o].get(h)
        if not 표o:
            return 하위
        n0 = 음합[o][h]
        return max(표o.get(c, 0) - .75, 0) / n0 + .75 * len(표o) / n0 * 하위

    def 연쇄점수(앞원, 후보원, 뒤원):
        열c = [c if c != " " else "␣"
               for c in " ".join(list(앞원) + [후보원] + list(뒤원))]
        시작칸 = len(" ".join(앞원)) + (1 if 앞원 else 0)
        끝칸 = min(len(열c), 시작칸 + len(후보원) + 5)
        합 = 0.0
        수 = 0
        for j in range(시작칸, 끝칸):
            합 += math.log2(max(음확률(tuple(열c[max(0, j-음N+1):j]), 열c[j]), 1e-12))
            수 += 1
        return 합 / max(1, 수)

    어간역 = collections.defaultdict(collections.Counter)
    for s원 in 문장흐름(min(음절문장, a1)):
        for w in s원:
            어간역[어간(w)][w] += 1
    print(f"  [음절모델] {time.time()-t2:.0f}s", flush=True)

    유효 = [w for w in 어휘 if 글몸펴기(w) is not None]
    유효번 = np.array([번호[w] for w in 유효], dtype=np.int64)
    글몸행렬 = np.zeros((len(유효), 비트폭), dtype=np.uint8)
    for i2, w in enumerate(유효):
        글몸행렬[i2] = 글몸펴기(w)
    접두색인 = collections.defaultdict(list)
    for w in 유효:
        접두색인[w[0]].append(w)
    _다리캐시 = {}

    def 다리(w):
        if w in _다리캐시:
            return _다리캐시[w]
        결 = {"글몸": [], "접두": []}
        v = 글몸펴기(w)
        if v is not None and len(유효) > 다리수:
            거리 = (글몸행렬 != v).sum(axis=1)
            결["글몸"] = [int(유효번[i2])
                          for i2 in np.argpartition(거리, 다리수)[:다리수]]
        풀 = 접두색인.get(w[0], [])
        결["접두"] = [번호[x] for x in sorted(풀, key=lambda x: -빈도[x])[:다리수]]
        _다리캐시[w] = 결
        return 결

    빈도순 = sorted(어휘, key=lambda w: (-빈도[w], w))
    순위 = {w: i for i, w in enumerate(빈도순)}

    t3 = time.time()
    특징 = []
    for i, s원 in enumerate(문장흐름(시험시작 + 시험문장수)):
        if i < 시험시작:
            continue
        s = [어간(w) for w in s원]
        for j in range(1, len(s)):
            ia, ib = 번호.get(s[j-1], -1), 번호.get(s[j], -1)
            if ib < 0 or (ia >= 0 and (ia, ib) in 직접앞):
                continue
            미등록실마리 = ia < 0
            b = s[j]
            r = 순위[b]
            풀 = [w for w in 빈도순[max(0, r-창):r+창+1] if w != b]
            if len(풀) < 후보수 - 1:
                continue
            후보 = [b] + rng.sample(풀, 후보수 - 1)
            rng.shuffle(후보)
            후번 = [번호[c] for c in 후보]
            좌 = s[max(0, j-K):j][::-1]
            우 = s[j+1:j+1+K]

            def 문맥벡(열, 표, 방식):
                z = np.zeros(d, dtype=np.float32)
                for t, w in enumerate(열):
                    if w in 번호:
                        z += 표[번호[w]] / (t + 1)
                    elif 방식 != "버림":
                        이웃 = 다리(w)[방식]
                        if 이웃:
                            z += 표[이웃].mean(axis=0) / (t + 1)
                return z

            좌벡 = {m: 문맥벡(좌, L, m) for m in ("버림", "글몸", "접두")}
            우벡 = {m: 문맥벡(우, R, m) for m in ("버림", "글몸", "접두")}
            앞원, 뒤원 = s원[max(0, j-3):j], s원[j+1:j+3]
            연쇄 = np.array([연쇄점수(앞원,
                                     어간역[c].most_common(1)[0][0] if 어간역[c] else c,
                                     뒤원) for c in 후보], dtype=np.float32)
            특징.append({"왼": {m: R[후번] @ 좌벡[m] for m in 좌벡},
                         "오": {m: L[후번] @ 우벡[m] for m in 우벡},
                         "연쇄": 연쇄, "정답": 후보.index(b),
                         "미등록": 미등록실마리})
            if len(특징) >= 질의상한 * 2:
                break
        if len(특징) >= 질의상한 * 2:
            break
    print(f"  [3패스] 질의 {len(특징):,} / {time.time()-t3:.0f}s", flush=True)
    if len(특징) < 200:
        raise RuntimeError(
            f"질의 {len(특징)}개 — 시험 구간이 비었거나 조건이 너무 빡세다. "
            f"시험시작={시험시작:,} 총문장={총문장:,} 을 확인할 것.")

    반 = len(특징) // 2
    조정, 시험 = 특징[:반], 특징[반:]
    n = max(1, len(시험))

    def 정규(v):
        sd = float(v.std())
        return (v - v.mean()) / sd if sd > 1e-9 else v * 0

    def 맞춤(모음, β, w, 방식):
        out = []
        for it in 모음:
            v = 정규(β * it["왼"][방식] + (1-β) * it["오"][방식]) + w * 정규(it["연쇄"])
            out.append(int(int(np.argmax(v)) == it["정답"]
                           and (v == v.max()).sum() == 1))
        return out

    격자 = [(β, w) for β in 좌우비 for w in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3)]
    결과, 선택 = {}, {}
    for 방식 in ("버림", "접두", "글몸"):
        최적 = max(격자, key=lambda p: sum(맞춤(조정, p[0], p[1], 방식)))
        선택[방식] = {"beta": 최적[0], "w": 최적[1]}
        결과[f"{방식}_재순위"] = 맞춤(시험, 최적[0], 최적[1], 방식)
        β0 = max(좌우비, key=lambda β: sum(맞춤(조정, β, 0.0, 방식)))
        결과[f"{방식}_임베단독"] = 맞춤(시험, β0, 0.0, 방식)

    미등록칸 = [i for i, it in enumerate(시험) if it["미등록"]]
    등록칸 = [i for i, it in enumerate(시험) if not it["미등록"]]
    브 = random.Random(씨앗 + 7)

    def 짝구간(a, b, 칸=None):
        칸 = 칸 if 칸 is not None else list(range(n))
        m = max(1, len(칸))
        vs = []
        for _ in range(2000):
            idx = [칸[브.randrange(m)] for _ in range(m)]
            vs.append(sum(a[i] for i in idx)/m - sum(b[i] for i in idx)/m)
        vs.sort()
        return [round(100*vs[50], 2), round(100*vs[1949], 2)]

    보고 = {
        "학습문장": 문장수, "어휘": V, "PPMI항목": 항목수, "질의": n,
        "미등록비율%": round(100*len(미등록칸)/max(1, n), 2),
        "조정선택": 선택, "총초": round(time.time()-시작, 1),
        "정확도%": {k: round(100*sum(v)/n, 2) for k, v in 결과.items()},
        "구간별%": {k: {"미등록": (round(100*sum(v[i] for i in 미등록칸)/len(미등록칸), 2)
                                  if 미등록칸 else None),
                        "등록": (round(100*sum(v[i] for i in 등록칸)/len(등록칸), 2)
                                 if 등록칸 else None)} for k, v in 결과.items()},
        "글몸−접두_95%": 짝구간(결과["글몸_재순위"], 결과["접두_재순위"]),
        "글몸−버림_95%": 짝구간(결과["글몸_재순위"], 결과["버림_재순위"]),
    }
    if 미등록칸:
        보고["글몸−접두_미등록95%"] = 짝구간(결과["글몸_재순위"],
                                            결과["접두_재순위"], 미등록칸)
        보고["글몸−버림_미등록95%"] = 짝구간(결과["글몸_재순위"],
                                            결과["버림_재순위"], 미등록칸)
    return 보고


모음 = []
for 문장수 in 학습스윕:
    print(f"\n===== 학습 {문장수:,} 문장 =====", flush=True)
    try:
        b = 한판(문장수)
    except MemoryError:
        print(f"  MemoryError — {문장수:,} 에서 램 한계. 스윕 중단.", flush=True)
        break
    except RuntimeError as e:
        print(f"  중단: {e}", flush=True)
        break
    모음.append(b)
    print(f"  질의 {b['질의']} / 미등록 {b['미등록비율%']}% / {b['총초']}s")
    for k, v in sorted(b["정확도%"].items(), key=lambda kv: -kv[1]):
        print(f"    {k:14s} {v:6.2f}%   "
              f"(미등록 {b['구간별%'][k]['미등록']} / 등록 {b['구간별%'][k]['등록']})")
    print(f"    글몸−접두 {b['글몸−접두_95%']}  글몸−버림 {b['글몸−버림_95%']}")
    if "글몸−접두_미등록95%" in b:
        print(f"    미등록구간 글몸−접두 {b['글몸−접두_미등록95%']}  "
              f"글몸−버림 {b['글몸−버림_미등록95%']}")
    with io.open(os.path.join(저장뿌리, "glim3_claude34_colab.json"),
                 "w", encoding="utf-8") as f:
        json.dump(모음, f, ensure_ascii=False, indent=1)

print("\n===== 데이터 곡선 =====")
print(f"{'학습문장':>12s} {'글몸_재순위':>12s} {'버림_재순위':>12s} {'접두_재순위':>12s}")
for b in 모음:
    print(f"{b['학습문장']:>12,} {b['정확도%']['글몸_재순위']:>11.2f}% "
          f"{b['정확도%']['버림_재순위']:>11.2f}% {b['정확도%']['접두_재순위']:>11.2f}%")
