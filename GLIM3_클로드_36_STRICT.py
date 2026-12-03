"""GLIM3 클로드_36 — 엄격 미본 + 대조군 확충

클로드_26/30 은 문장을 통째로 리스트에 들고 있었다. 1.8M 문장에서
`원문 + 쪼갠 + 슬라이스 사본`이 겹쳐 프로세스가 죽었다(실측 3회).
램 여유가 2GB대일 때는 어떤 규모도 못 돌린다.

이 판은 **문장을 저장하지 않는다.** 파일을 여러 번 훑으며 카운터만 남긴다.

  1패스: 어절 빈도 -> 어휘 확정, 꼬리 사전
  2패스: 학습 구간의 공기 카운트 -> SPPMI -> SVD
  3패스: 조정/시험 구간에서 질의만 뽑아 특징 벡터로 바꿔 저장
         (문장은 버리고 8후보 점수만 남긴다)

메모리는 어휘 크기 × d 와 공기 카운터에만 비례한다. 문장 수와 무관하다.
성능 계산은 클로드_26(양방향, β) 과 동일하므로 결과는 직접 비교된다.
"""
from __future__ import annotations

import collections
import gc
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
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

뿌리 = Path(__file__).resolve().parent
본문경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")
씨앗 = 26201
후보수 = 8
창 = 60
좌우비 = (0.3, 0.4, 0.5, 0.6)
음N = 5
다리수 = 16
방식목록 = ("버림", "글몸", "무작위", "접두", "편집")
음절폭 = 3
비트폭 = 58 * 음절폭
시험시작 = 2000000     # 시험 문장은 파일 안 고정 구간에서만 뽑는다
시험문장수 = 200000


from glim_encoder import encode_syllable  # noqa: E402

_음절캐시: dict[str, np.ndarray | None] = {}


def 음절비트(c: str):
    if c not in _음절캐시:
        try:
            b = encode_syllable(c)
            v = np.frombuffer(b.encode(), dtype=np.uint8) - ord("0")
            _음절캐시[c] = v if v.size == 58 else None
        except Exception:
            _음절캐시[c] = None
    return _음절캐시[c]


def 글몸펴기(w: str):
    """앞 음절폭 개 음절의 글몸을 이어붙인다. 클로드_05/06과 같은 좌표."""
    한 = [c for c in w if 음절비트(c) is not None]
    if not 한:
        return None
    v = np.zeros(비트폭, dtype=np.uint8)
    for i, c in enumerate(한[:음절폭]):
        v[i * 58:(i + 1) * 58] = 음절비트(c)
    return v


def 문장흐름(문장수: int):
    """파일에서 문장을 하나씩 흘려보낸다. 리스트로 모으지 않는다."""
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


def 주(문장수: int, W: int, 시프트: float, d: int, K: int, V상한: int,
       음절문장: int = 300000):
    시작 = time.time()
    rng = random.Random(씨앗)

    # ---- 1패스: 빈도와 꼬리 -------------------------------------------
    빈도 = collections.Counter()
    끝음절 = collections.Counter()
    총문장 = 0
    for s in 문장흐름(문장수):
        총문장 += 1
        for w in s:
            if w:
                끝음절[w[-1]] += 1
    꼬리 = {c for c, _ in 끝음절.most_common(40)}
    del 끝음절

    def 어간(w):
        return w[:-1] if len(w) >= 2 and w[-1] in 꼬리 else w

    # 시험 구간을 **파일 안 고정 위치**로 잡는다.
    # 이전 구조(앞 80% 학습 / 뒤 20% 시험)는 데이터 크기를 바꾸면 시험 문장도
    # 통째로 바뀌어, 서로 다른 시험지에서 나온 숫자를 비교하게 된다(실측: 1.4M
    # 75.00% > 1.8M 72.83%). 학습만 늘리고 시험은 같은 문장으로 고정한다.
    a1 = min(문장수, 시험시작)
    for i, s in enumerate(문장흐름(a1)):
        for w in s:
            빈도[어간(w)] += 1
    어휘 = [w for w, _ in 빈도.most_common(V상한)]
    번호 = {w: i for i, w in enumerate(어휘)}
    V = len(어휘)
    일패스초 = time.time() - 시작

    # ---- 2패스: 공기 카운트 -------------------------------------------
    t0 = time.time()
    공기 = collections.Counter()
    직접앞 = set()
    for i, s원 in enumerate(문장흐름(문장수)):
        if i >= a1:
            break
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
                # 미본 판정은 **학습에 들어간 모든 거리**를 봐야 한다.
                # 거리 1만 검사하면 거리 2~5에서 이미 본 쌍이 '미본'으로 새어든다.
                # SPPMI 가 거리 W 까지 학습하므로 그 전부를 본 것으로 친다.
                직접앞.add((ia, ib))
    이패스초 = time.time() - t0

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
    svd초 = time.time() - t1

    # ---- 음절 표면 연쇄 모델 (다른 층위 신호) ---------------------------
    # 900k 실측에서 이 신호가 임베딩 단독 대비 +3.92%p, 95% [2.58, 5.33] 였다.
    # 표면 통계는 어절 공기보다 빨리 포화하므로 앞 음절문장 개만 쓴다.
    t음 = time.time()
    음표 = [collections.defaultdict(collections.Counter) for _ in range(음N)]
    for i, s원 in enumerate(문장흐름(min(음절문장, a1))):
        열c = [c if c != " " else "␣" for c in " ".join(s원)]
        for j, x in enumerate(열c):
            for o in range(음N):
                if j - o < 0:
                    break
                음표[o][tuple(열c[j - o:j])][x] += 1
    음합 = [{h: sum(v.values()) for h, v in 음표[o].items()} for o in range(음N)]
    음기호 = max(1, len(음표[0][()]))
    음초 = time.time() - t음

    def 음확률(h, c):
        o = len(h)
        if o == 0:
            표0 = 음표[0][()]
            n0 = 음합[0][()]
            return max(표0.get(c, 0) - 0.75, 0) / n0 + 0.75 * len(표0) / n0 / 음기호
        하위 = 음확률(h[1:], c)
        표o = 음표[o].get(h)
        if not 표o:
            return 하위
        n0 = 음합[o][h]
        return max(표o.get(c, 0) - 0.75, 0) / n0 + 0.75 * len(표o) / n0 * 하위

    def 연쇄점수(앞원, 후보원, 뒤원):
        열c = [c if c != " " else "␣"
               for c in " ".join(list(앞원) + [후보원] + list(뒤원))]
        시작칸 = len(" ".join(앞원)) + (1 if 앞원 else 0)
        끝칸 = min(len(열c), 시작칸 + len(후보원) + 5)
        합 = 0.0
        수 = 0
        for j in range(시작칸, 끝칸):
            h = tuple(열c[max(0, j - 음N + 1):j])
            합 += math.log2(max(음확률(h, 열c[j]), 1e-12))
            수 += 1
        return 합 / max(1, 수)

    # ---- 글몸 다리: 미등록 실마리를 등록어에 잇는다 ---------------------
    # 클로드_06 실측: 미등록 실마리가 질의의 54.9%였고, 그 구간에서 글몸 다리가
    # 문자열 접두 대비 [1.70, 4.40] 으로 이겼다(모든 규모에서, 격차는 규모와 함께 증가).
    # 지금 파이프라인은 그 구간을 아예 질의에서 빼고 있어 글림 기여가 0이다.
    유효 = [w for w in 어휘 if 글몸펴기(w) is not None]
    유효번 = np.array([번호[w] for w in 유효], dtype=np.int64)
    글몸행렬 = np.zeros((len(유효), 비트폭), dtype=np.uint8)
    for i2, w in enumerate(유효):
        글몸행렬[i2] = 글몸펴기(w)
    접두색인 = collections.defaultdict(list)
    for w in 유효:
        접두색인[w[0]].append(w)
    _다리캐시: dict[str, dict] = {}

    # 대조군 확충: 글몸 구조를 깨뜨린 맞춤 무작위 부호.
    # 같은 폭·같은 비트밀도인데 자모 구조만 없앤다. 글몸이 이걸 못 이기면
    # '한글 구조 때문'이 아니라 '아무 고정 부호나 있으면 되는 것'이다.
    _무rng = np.random.default_rng(씨앗 + 99)
    무작위행렬 = np.zeros_like(글몸행렬)
    for i2 in range(len(유효)):
        무작위행렬[i2] = _무rng.permutation(글몸행렬[i2])
    _무캐시: dict[str, np.ndarray] = {}

    def 무작위부호(w):
        if w not in _무캐시:
            v = 글몸펴기(w)
            _무캐시[w] = (_무rng.permutation(v) if v is not None else None)
        return _무캐시[w]

    def 편집거리(a, b, 상한=99):
        """자모 수준이 아닌 음절 수준 편집거리 — 값싼 문자열 유사도 대조군."""
        if abs(len(a) - len(b)) > 상한:
            return 상한
        앞 = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            현 = [i]
            for j, cb in enumerate(b, 1):
                현.append(min(앞[j] + 1, 현[j-1] + 1, 앞[j-1] + (ca != cb)))
            앞 = 현
        return 앞[-1]

    def 다리(w):
        """미등록 낱말 w 를 등록어 이웃으로 잇는다. 네 방식을 함께 만든다.
             글몸   : 글몸 비트 최근접 (주력)
             무작위 : 같은 폭·밀도의 구조 없는 부호 (글림 고유성 판정)
             접두   : 첫 음절 일치 (값싼 문자열 규칙)
             편집   : 음절 편집거리 최근접 (문자열 유사도 상한)"""
        if w in _다리캐시:
            return _다리캐시[w]
        결 = {"글몸": [], "무작위": [], "접두": [], "편집": []}
        v = 글몸펴기(w)
        if v is not None and len(유효) > 다리수:
            거리 = (글몸행렬 != v).sum(axis=1)
            결["글몸"] = [int(유효번[i2])
                          for i2 in np.argpartition(거리, 다리수)[:다리수]]
            vr = 무작위부호(w)
            거리r = (무작위행렬 != vr).sum(axis=1)
            결["무작위"] = [int(유효번[i2])
                            for i2 in np.argpartition(거리r, 다리수)[:다리수]]
        풀 = 접두색인.get(w[0], [])
        결["접두"] = [번호[x] for x in
                      sorted(풀, key=lambda x: -빈도[x])[:다리수]]
        # 편집거리는 전 어휘 대상이면 너무 비싸다. 첫 음절이 같거나 길이가
        # 비슷한 후보로 좁힌 뒤 잰다.
        좁힘 = (접두색인.get(w[0], []) or [])[:400]
        if len(좁힘) < 다리수:
            좁힘 = 좁힘 + [x for x in 유효[:2000] if abs(len(x) - len(w)) <= 1]
        결["편집"] = [번호[x] for x in
                      sorted(좁힘, key=lambda x: (편집거리(w, x), -빈도[x]))[:다리수]]
        _다리캐시[w] = 결
        return 결

    빈도순 = sorted(어휘, key=lambda w: (-빈도[w], w))
    순위 = {w: i for i, w in enumerate(빈도순)}
    어간역 = collections.defaultdict(collections.Counter)
    for i, s원 in enumerate(문장흐름(min(음절문장, a1))):
        for w in s원:
            어간역[어간(w)][w] += 1

    # ---- 3패스: 시험 구간에서 질의를 특징으로 바꿔 저장 -----------------
    t2 = time.time()
    특징 = []
    for i, s원 in enumerate(문장흐름(시험시작 + 시험문장수)):
        if i < 시험시작:
            continue
        s = [어간(w) for w in s원]
        for j in range(1, len(s)):
            ia, ib = 번호.get(s[j - 1], -1), 번호.get(s[j], -1)
            # 정답은 어휘 안이어야 하지만 **실마리는 미등록도 받는다**.
            # ia < 0 인 질의가 글몸 다리가 일하는 자리다.
            if ib < 0 or (ia >= 0 and (ia, ib) in 직접앞):
                continue
            미등록실마리 = ia < 0
            b = s[j]
            r = 순위[b]
            풀 = [w for w in 빈도순[max(0, r - 창):r + 창 + 1] if w != b]
            if len(풀) < 후보수 - 1:
                continue
            후보 = [b] + rng.sample(풀, 후보수 - 1)
            rng.shuffle(후보)
            후번 = [번호[c] for c in 후보]
            좌 = s[max(0, j - K):j][::-1]
            우 = s[j + 1:j + 1 + K]
            # 좌우 문맥 벡터를 세 방식으로 만든다.
            #   버림 : 미등록 낱말은 기여 0 (지금까지의 방식)
            #   글몸 : 미등록 낱말을 글몸 최근접 등록어 평균으로 대체
            #   접두 : 같은 일을 첫 음절 일치로 (글림 고유성 대조군)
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

            좌벡 = {m: 문맥벡(좌, L, m) for m in 방식목록}
            우벡 = {m: 문맥벡(우, R, m) for m in 방식목록}
            z좌, z우 = 좌벡["버림"], 우벡["버림"]
            앞원 = s원[max(0, j - 3):j]
            뒤원 = s원[j + 1:j + 3]
            연쇄 = np.array(
                [연쇄점수(앞원,
                          어간역[c].most_common(1)[0][0] if 어간역[c] else c,
                          뒤원) for c in 후보], dtype=np.float32)
            특징.append({
                "왼": {m: R[후번] @ 좌벡[m] for m in 좌벡},
                "오": {m: L[후번] @ 우벡[m] for m in 우벡},
                "연쇄": 연쇄, "정답": 후보.index(b), "미등록": 미등록실마리})
            if len(특징) >= 2400:
                break
        if len(특징) >= 2400:
            break
    삼패스초 = time.time() - t2

    # 앞 절반을 조정, 뒤 절반을 시험으로 쓴다(같은 구간이지만 질의가 다르다)
    반 = len(특징) // 2
    조정, 시험 = 특징[:반], 특징[반:]
    n = max(1, len(시험))

    def 정규(v):
        s = float(v.std())
        return (v - v.mean()) / s if s > 1e-9 else v * 0

    def 맞춤(모음, β, w, 방식):
        맞 = []
        for it in 모음:
            v = 정규(β * it["왼"][방식] + (1 - β) * it["오"][방식]) \
                + w * 정규(it["연쇄"])
            맞.append(int(int(np.argmax(v)) == it["정답"]
                          and (v == v.max()).sum() == 1))
        return 맞

    격자 = [(β, w) for β in 좌우비 for w in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3)]
    결과 = {}
    선택 = {}
    for 방식 in 방식목록:
        최적 = max(격자, key=lambda p: sum(맞춤(조정, p[0], p[1], 방식)))
        선택[방식] = {"beta": 최적[0], "w": 최적[1]}
        결과[f"{방식}_재순위"] = 맞춤(시험, 최적[0], 최적[1], 방식)
        β0 = max(좌우비, key=lambda β: sum(맞춤(조정, β, 0.0, 방식)))
        결과[f"{방식}_임베단독"] = 맞춤(시험, β0, 0.0, 방식)

    미등록칸 = [i for i, it in enumerate(시험) if it["미등록"]]
    등록칸 = [i for i, it in enumerate(시험) if not it["미등록"]]

    보고 = {
        "문장": 총문장, "어휘": V, "W": W, "d": d, "K": K,
        "질의": n, "PPMI항목": 항목수,
        "1패스초": round(일패스초, 1), "2패스초": round(이패스초, 1),
        "SVD초": round(svd초, 1), "3패스초": round(삼패스초, 1),
        "우연선%": round(100 / 후보수, 2),
        "정확도%": {k: round(100 * sum(v) / n, 2) for k, v in 결과.items()},
    }
    # ---- 커버리지-정밀도 곡선: 확신할 때만 답한다 ----------------------
    # 8지선다 top1 100%는 이 과제에서 정의상 불가능하다(그 자리에 올 수 있는
    # 낱말이 여럿이다 — top2 81.33% / top3 88.17%가 그 증거).
    # 글림 정통 방식은 127이 보여준 대로 **좁게 확신하고 나머지는 보류**하는 것이다
    # (127: 정밀도 89.1% / 커버 7.18%).
    # 여기서는 1등과 2등의 점수 마진을 확신도로 삼아, 커버리지를 낮출 때
    # 정밀도가 어디까지 오르는지 — 100%가 되는 지점이 있는지 — 를 잰다.
    최적글몸 = 선택["글몸"]

    def 마진과정답(모음):
        out = []
        for it in 모음:
            v = 정규(최적글몸["beta"] * it["왼"]["글몸"]
                     + (1 - 최적글몸["beta"]) * it["오"]["글몸"]) \
                + 최적글몸["w"] * 정규(it["연쇄"])
            순 = np.sort(v)[::-1]
            마진 = float(순[0] - 순[1])
            맞음 = int(int(np.argmax(v)) == it["정답"]
                       and (v == v.max()).sum() == 1)
            out.append((마진, 맞음))
        return out

    곡선입력 = 마진과정답(시험)
    곡선입력.sort(key=lambda x: -x[0])          # 확신 높은 순
    곡선 = []
    누적 = 0
    for i, (_, 맞음) in enumerate(곡선입력, 1):
        누적 += 맞음
        if i % max(1, len(곡선입력) // 40) == 0 or i == len(곡선입력):
            곡선.append({"커버%": round(100 * i / len(곡선입력), 2),
                         "정밀도%": round(100 * 누적 / i, 2), "응답수": i})
    보고["커버리지_정밀도곡선"] = 곡선
    만점 = [c for c in 곡선 if c["정밀도%"] >= 100.0 and c["응답수"] >= 20]
    보고["정밀도100_최대커버%"] = 만점[-1]["커버%"] if 만점 else None
    보고["정밀도100_응답수"] = 만점[-1]["응답수"] if 만점 else 0
    구간표 = {}
    for 목표 in (100.0, 99.0, 95.0, 90.0, 85.0):
        해당 = [c for c in 곡선 if c["정밀도%"] >= 목표 and c["응답수"] >= 20]
        구간표[f"정밀도{목표}이상_최대커버%"] = 해당[-1]["커버%"] if 해당 else None
    보고["정밀도별_최대커버"] = 구간표

    보고["조정선택"] = 선택
    보고["미등록실마리수"] = len(미등록칸)
    보고["미등록비율%"] = round(100 * len(미등록칸) / n, 2)
    보고["구간별정확도%"] = {
        k: {"미등록": (round(100 * sum(v[i] for i in 미등록칸) / len(미등록칸), 2)
                       if 미등록칸 else None),
            "등록": (round(100 * sum(v[i] for i in 등록칸) / len(등록칸), 2)
                     if 등록칸 else None)}
        for k, v in 결과.items()}

    브 = random.Random(씨앗 + 7)

    def 짝구간(a, b, 칸=None):
        칸 = 칸 if 칸 is not None else list(range(n))
        m = max(1, len(칸))
        vs = []
        for _ in range(2000):
            idx = [칸[브.randrange(m)] for _ in range(m)]
            vs.append(sum(a[i] for i in idx) / m - sum(b[i] for i in idx) / m)
        vs.sort()
        return [round(100 * vs[50], 2), round(100 * vs[1949], 2)]

    # 글몸이 네 대조군을 **모두** 이겨야 '한글 구조 덕'이라고 말할 수 있다.
    for 상대 in ("버림", "무작위", "접두", "편집"):
        보고[f"글몸−{상대}_95%"] = 짝구간(
            결과["글몸_재순위"], 결과[f"{상대}_재순위"])
        if 미등록칸:
            보고[f"글몸−{상대}_미등록95%"] = 짝구간(
                결과["글몸_재순위"], 결과[f"{상대}_재순위"], 미등록칸)
    보고["최고팔"] = max(결과, key=lambda k: sum(결과[k]))
    보고["코드SHA256"] = hashlib.sha256(
        Path(__file__).resolve().read_bytes()).hexdigest().upper()
    return 보고


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    W = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    시프트 = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    d = int(sys.argv[4]) if len(sys.argv) > 4 else 512
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 32
    V상한 = int(sys.argv[6]) if len(sys.argv) > 6 else 60000
    음절문장 = int(sys.argv[7]) if len(sys.argv) > 7 else 300000
    보고 = 주(문장수, W, 시프트, d, K, V상한, 음절문장)
    (뿌리 / f"glim3_claude33_bridge_{문장수}_d{d}_V{V상한}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['어휘']} W={W} d={d} K={K} "
          f"질의 {보고['질의']} 항목 {보고['PPMI항목']:,}")
    print(f"시간 1패스 {보고['1패스초']}s / 2패스 {보고['2패스초']}s / "
          f"SVD {보고['SVD초']}s / 3패스 {보고['3패스초']}s")
    for k, v in sorted(보고["정확도%"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:14s} {v:6.2f}%")
    print(f"미등록 실마리 {보고['미등록실마리수']} / {보고['질의']} "
          f"= {보고['미등록비율%']}%")
    for k, v in 보고["구간별정확도%"].items():
        print(f"  {k:14s} 미등록 {str(v['미등록']):>7s}%  등록 {str(v['등록']):>7s}%")
    print("글몸 대 대조군 (95% 구간, 0 위여야 우위):")
    for 상대 in ("버림", "무작위", "접두", "편집"):
        전체 = 보고.get(f"글몸−{상대}_95%")
        미등 = 보고.get(f"글몸−{상대}_미등록95%")
        print(f"  vs {상대:4s} 전체 {str(전체):>16s}   미등록 {str(미등):>16s}")
    if "글몸−접두_미등록구간95%" in 보고:
        print(f"미등록구간: 글몸−접두 {보고['글몸−접두_미등록구간95%']}  "
              f"글몸−버림 {보고['글몸−버림_미등록구간95%']}")
