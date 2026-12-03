"""GLIM3_235 이웃빌림 v2 — 허브 제거판

234 부검:
  이웃집합빌림 20.03%가 빈도 17.61%와 붙어버렸다. 원인은 두 곳 모두 raw count다.
  (1) 최근접 이웃을 '공유 이웃 개수'로 뽑으면 흔한 이웃을 많이 가진 허브가 뽑힌다.
  (2) 빌림 점수를 raw C(a',b)로 합치면 흔한 b가 이긴다.

v2 변경 (셋 다 허브 억제):
  A. 유사도를 공유 이웃의 PPMI 합으로 — 흔한 이웃은 기여가 0에 가깝다.
  B. 빌림 점수를 PPMI 합으로 — 흔한 b가 이기지 못한다.
  C. 꼬리 정규화를 글몸 종성 마스크로 — 233 실측에서 은/는·을/를·이/가·과/와·
     으로/로 다섯 쌍이 종성 마스크에서 전부 합류하는 것을 확인했다. 어휘 정규화
     단계에서 글림이 일한다(거리 좌표가 아니라).

대조군은 234와 동일 + raw 이웃집합빌림(=234 주력)을 넣어 v2 이득을 분리한다.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import math
import random
import sys
from pathlib import Path

뿌리 = Path(__file__).resolve().parent
본문경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")
씨앗 = 23501
어휘상한 = 30000
후보수 = 8
이웃수 = 32

가 = 0xAC00
초성수, 중성수, 종성수 = 19, 21, 28


def 분해(글자: str):
    코드 = ord(글자) - 가
    if not (0 <= 코드 < 초성수 * 중성수 * 종성수):
        return None
    return (코드 // (종성수 * 중성수), (코드 // 종성수) % 중성수, 코드 % 종성수)


def 종성코드(글자: str):
    """글몸 종성 슬롯만 남긴 코드. 233에서 이형태 5쌍 합류를 확인한 마스크."""
    분 = 분해(글자)
    return None if 분 is None else 분[2]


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


def 꼬리집합만들기(문장들, 상위: int = 40):
    """마지막 음절을 종성코드로 접은 뒤 빈도 상위를 꼬리로 본다.
       사람이 목록을 쓰지 않고, 글몸 마스크 + 코퍼스 빈도가 경계를 긋는다."""
    끝 = collections.Counter()
    for s in 문장들:
        for w in s:
            if w and 종성코드(w[-1]) is not None:
                끝[w[-1]] += 1
    return {c for c, _ in 끝.most_common(상위)}


def 어간(w: str, 꼬리) -> str:
    return w[:-1] if len(w) >= 2 and w[-1] in 꼬리 else w


def 주(문장수: int):
    rng = random.Random(씨앗)
    원 = 코퍼스읽기(문장수)
    꼬리 = 꼬리집합만들기(원)
    문장들 = [[어간(w, 꼬리) for w in s] for s in 원]
    분할 = int(len(문장들) * 0.8)
    학습문, 시험문 = 문장들[:분할], 문장들[분할:]

    빈도 = collections.Counter()
    for s in 학습문:
        빈도.update(s)
    어휘 = [w for w, _ in 빈도.most_common(어휘상한)]
    어휘집합 = set(어휘)

    C = collections.defaultdict(collections.Counter)
    진입 = collections.Counter()
    전체 = 0
    for s in 학습문:
        for a, b in zip(s, s[1:]):
            if a in 어휘집합 and b in 어휘집합:
                C[a][b] += 1
                진입[b] += 1
                전체 += 1

    행합 = {a: sum(v.values()) for a, v in C.items()}

    def ppmi(a, b):
        n = C[a].get(b, 0)
        if n == 0:
            return 0.0
        v = math.log2(n * 전체 / (행합[a] * 진입[b]))
        return v if v > 0 else 0.0

    # PPMI 프로필 (희소) — 유사도와 빌림에 공통으로 쓴다
    프로 = {}
    for a, 이웃 in C.items():
        d = {b: ppmi(a, b) for b in 이웃}
        프로[a] = {b: v for b, v in d.items() if v > 0}

    역색인 = collections.defaultdict(list)
    for a, d in 프로.items():
        for b in d:
            역색인[b].append(a)

    def 최근접PPMI(a, M):
        점 = collections.Counter()
        for b, va in 프로.get(a, {}).items():
            열 = 역색인[b]
            if len(열) > 3000:
                continue
            for a2 in 열:
                if a2 != a:
                    점[a2] += va * 프로[a2][b]
        return [w for w, _ in 점.most_common(M)]

    def 최근접RAW(a, M):
        점 = collections.Counter()
        for b in C.get(a, {}):
            열 = 역색인[b]
            if len(열) > 3000:
                continue
            for a2 in 열:
                if a2 != a:
                    점[a2] += 1
        return [w for w, _ in 점.most_common(M)]

    칸별 = collections.defaultdict(list)
    for w in 어휘:
        칸별[max(진입[w], 1).bit_length() - 1].append(w)

    본쌍 = {(a, b) for a in C for b in C[a]}
    질의 = []
    for s in 시험문:
        for a, b in zip(s, s[1:]):
            if a in 어휘집합 and b in 어휘집합 and (a, b) not in 본쌍 and a in C:
                질의.append((a, b))
    rng.shuffle(질의)
    질의 = 질의[:1500]

    팔 = ("PPMI빌림", "RAW이웃집합빌림", "PPMI이웃RAW빌림",
          "직접C", "진입차수", "빈도")
    미시 = {k: [] for k in 팔}
    실행 = 0

    for a, b in 질의:
        칸 = max(진입[b], 1).bit_length() - 1
        풀 = [w for w in 칸별[칸] if w != b and (a, w) not in 본쌍]
        if len(풀) < 후보수 - 1:
            continue
        후보 = [b] + rng.sample(풀, 후보수 - 1)
        rng.shuffle(후보)
        실행 += 1

        이웃P = 최근접PPMI(a, 이웃수)
        이웃R = 최근접RAW(a, 이웃수)

        점수 = {}
        # A+B: PPMI 이웃 + PPMI 빌림
        s1 = collections.Counter()
        for a2 in 이웃P:
            for t, v in 프로[a2].items():
                s1[t] += v
        점수["PPMI빌림"] = {c: s1[c] for c in 후보}
        # 234 주력 재현: RAW 이웃 + RAW 빌림
        s2 = collections.Counter()
        for a2 in 이웃R:
            for t, n in C[a2].items():
                s2[t] += n
        점수["RAW이웃집합빌림"] = {c: s2[c] for c in 후보}
        # 분리: PPMI 이웃 + RAW 빌림 (어느 쪽 변경이 일했는지)
        s3 = collections.Counter()
        for a2 in 이웃P:
            for t, n in C[a2].items():
                s3[t] += n
        점수["PPMI이웃RAW빌림"] = {c: s3[c] for c in 후보}

        점수["직접C"] = {c: C[a].get(c, 0) for c in 후보}
        점수["진입차수"] = {c: 진입[c] for c in 후보}
        점수["빈도"] = {c: 빈도[c] for c in 후보}

        for 이름 in 팔:
            값 = 점수[이름]
            최고 = max(값.values())
            선두 = [c for c, v in 값.items() if v == 최고]
            미시[이름].append(int(최고 > 0 and len(선두) == 1 and 선두[0] == b))

    n = max(1, 실행)
    보고 = {
        "문장": len(문장들), "어휘": len(어휘), "질의": 실행,
        "연결종": sum(len(v) for v in C.values()), "연결합": 전체,
        "우연선%": round(100 / 후보수, 2),
        "미시정확도%": {k: round(100 * sum(v) / n, 2) for k, v in 미시.items()},
    }
    if 실행 == 0:
        보고["판정"] = "NO_SCORE_NO_QUERY"
        return 보고

    주력 = "PPMI빌림"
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

    보고["짝부트95%"] = {k: 구간(v) for k, v in 차이.items()}
    보고["최강대조군대비95%"] = 구간(최강)
    보고["코드SHA256"] = hashlib.sha256(
        Path(__file__).resolve().read_bytes()).hexdigest().upper()
    return 보고


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    보고 = 주(문장수)
    (뿌리 / f"glim3_235_ppmi_loan_{문장수}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['어휘']} 연결 {보고['연결종']}종/{보고['연결합']}회 질의 {보고['질의']}")
    for k, v in 보고["미시정확도%"].items():
        print(f"  {k:16s} {v:6.2f}%")
    if "최강대조군대비95%" in 보고:
        print("최강대조군대비 95%:", 보고["최강대조군대비95%"])
