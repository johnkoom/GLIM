"""GLIM3_234 이웃빌림 — 분포 프로필을 글몸 비트에 실어 미본 연결을 빌린다

교리 배치:
  의미     = 단어 A와 단어 B가 코퍼스에서 얼마나 연결됐나 (내용은 전부 코퍼스)
  글림비트 = 거리 연산의 매체 (의미 원천 아님)

원리:
  1. 코퍼스에서 인접 단어쌍 C(a,b)를 센다.                     <- 연결은 코퍼스에서
  2. 단어 a의 프로필 = a의 이웃들의 글몸 비트 다수결.            <- 비트는 그릇
     `먹다`의 이웃이 `밥을/점심을/김치를`이면 목적격 종성이 켜진다.
     내용은 이웃 집합(코퍼스)이 정하고, 비트는 그걸 담을 뿐이다.
  3. 미본 쌍 (a,b): 프로필이 가까운 a'들의 실제 연결 C(a',b)를 빌린다.
     가까움 = XNOR + popcount.                                <- 글림 이점
  4. 출력은 선택 + 가역 복원. 가중 평균 없음.

자기기만 방지 대조군:
  무작위해시 서명  — 같으면 글림 구조 기여 0 (203이 못 판정한 지점)
  글몸직접 거리    — 이기면 소리 닮음으로 의미를 찾은 것이므로 이 설계는 무효
  직접 C(a,b)      — 미본이라 0. 하한 확인
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glim_encoder import encode_syllable  # noqa: E402

뿌리 = Path(__file__).resolve().parent
본문경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")
씨앗 = 23401
어휘상한 = 30000
후보수 = 8
이웃수 = 32          # 빌려올 최근접 단어 수
비트폭 = 116         # 첫 음절 58 + 끝 음절 58

_음절캐시: dict[str, np.ndarray | None] = {}


def 음절비트(글자: str):
    if 글자 in _음절캐시:
        return _음절캐시[글자]
    try:
        b = encode_syllable(글자)          # '0101...' 58자 문자열
        v = np.frombuffer(b.encode(), dtype=np.uint8) - ord("0")
        if v.size != 58:
            v = None
    except Exception:
        v = None
    _음절캐시[글자] = v
    return v


def 글몸(어절: str):
    """첫 음절 58 + 끝 음절 58 = 116비트. 한글이 없으면 None."""
    한글 = [c for c in 어절 if 음절비트(c) is not None]
    if not 한글:
        return None
    return np.concatenate([음절비트(한글[0]), 음절비트(한글[-1])])


def 꼬리사전(문장들, 상위: int = 40):
    """어절 마지막 음절의 빈도 상위를 꼬리로 간주한다.
       목록을 사람이 쓰지 않는다 — 코퍼스가 경계를 긋는다."""
    끝음절 = collections.Counter()
    for s in 문장들:
        for 어절 in s:
            if 어절 and 음절비트(어절[-1]) is not None:
                끝음절[어절[-1]] += 1
    return {c for c, _ in 끝음절.most_common(상위)}


def 어간(어절: str, 꼬리집합) -> str:
    """마지막 음절이 꼬리집합에 있으면 뗀다. 떼서 비면 원형 유지."""
    if len(어절) >= 2 and 어절[-1] in 꼬리집합:
        return 어절[:-1]
    return 어절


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


def 주(문장수: int, 태그: str):
    rng = random.Random(씨앗)
    원문장들 = 코퍼스읽기(문장수)
    꼬리 = 꼬리사전(원문장들)
    문장들 = [[어간(w, 꼬리) for w in s] for s in 원문장들]
    분할 = int(len(문장들) * 0.8)
    학습문, 시험문 = 문장들[:분할], 문장들[분할:]

    빈도 = collections.Counter()
    for s in 학습문:
        빈도.update(s)
    어휘 = [w for w, _ in 빈도.most_common(어휘상한) if 글몸(w) is not None]
    번호 = {w: i for i, w in enumerate(어휘)}
    V = len(어휘)

    # --- 1. 코퍼스 연결 C(a,b) : 인접 어절쌍 -------------------------------
    C = collections.defaultdict(collections.Counter)
    진입 = collections.Counter()
    for s in 학습문:
        for a, b in zip(s, s[1:]):
            if a in 번호 and b in 번호:
                C[a][b] += 1
                진입[b] += 1

    # --- 2. 프로필 = 이웃들의 글몸 비트 다수결 -----------------------------
    글몸행렬 = np.zeros((V, 비트폭), dtype=np.uint8)
    for w, i in 번호.items():
        글몸행렬[i] = 글몸(w)

    hrng = np.random.default_rng(씨앗)
    무작위글몸 = hrng.integers(0, 2, size=(V, 비트폭), dtype=np.uint8)

    누적 = np.zeros((V, 비트폭), dtype=np.int32)
    누적H = np.zeros((V, 비트폭), dtype=np.int32)
    차수 = np.zeros(V, dtype=np.int32)
    for a, 이웃 in C.items():
        ia = 번호[a]
        idx = np.fromiter((번호[b] for b in 이웃), dtype=np.int32, count=len(이웃))
        w = np.fromiter(이웃.values(), dtype=np.int32, count=len(이웃))[:, None]
        누적[ia] = (글몸행렬[idx].astype(np.int32) * w).sum(0)
        누적H[ia] = (무작위글몸[idx].astype(np.int32) * w).sum(0)
        차수[ia] = int(w.sum())

    프로필 = (누적 * 2 > 차수[:, None]).astype(np.uint8)
    프로필H = (누적H * 2 > 차수[:, None]).astype(np.uint8)

    유효 = 차수 > 0

    def 최근접(서명행렬, ia, M):
        """XNOR+popcount 거리 상위 M. 자기 자신 제외."""
        d = (서명행렬 != 서명행렬[ia]).sum(axis=1)
        d = np.where(유효, d, 10**6)
        d[ia] = 10**6
        return np.argpartition(d, M)[:M]

    # --- 3. 미본 질의 만들기 ------------------------------------------------
    칸별 = collections.defaultdict(list)
    for w in 어휘:
        칸별[max(진입[w], 1).bit_length() - 1].append(w)

    질의 = []
    본쌍 = {(a, b) for a in C for b in C[a]}
    for s in 시험문:
        for a, b in zip(s, s[1:]):
            if a in 번호 and b in 번호 and (a, b) not in 본쌍 and 차수[번호[a]] > 0:
                질의.append((a, b))
    rng.shuffle(질의)
    질의 = 질의[:1500]

    # 이웃집합 자체를 좌표로 쓰는 팔 (글몸 비트를 안 쓴다).
    # 글림 기여가 정확도에 있는지, 아니면 저장·연산 비용에만 있는지 가른다.
    역색인 = collections.defaultdict(list)
    for a, 이웃 in C.items():
        for b in 이웃:
            역색인[b].append(a)

    def 집합최근접(a, M):
        공유 = collections.Counter()
        for b in C[a]:
            if len(역색인[b]) > 2000:      # 초고빈도 이웃은 변별력 0
                continue
            for a2 in 역색인[b]:
                if a2 != a:
                    공유[a2] += 1
        return [번호[w] for w, _ in 공유.most_common(M)]

    팔 = ("이웃빌림", "이웃집합빌림", "무작위해시빌림", "글몸직접빌림",
          "직접C", "진입차수", "빈도")
    미시 = {k: [] for k in 팔}
    실행질의 = 0

    for a, b in 질의:
        칸 = max(진입[b], 1).bit_length() - 1
        풀 = [w for w in 칸별[칸] if w != b and (a, w) not in 본쌍]
        if len(풀) < 후보수 - 1:
            continue
        오답 = rng.sample(풀, 후보수 - 1)
        후보 = [b] + 오답
        rng.shuffle(후보)
        실행질의 += 1
        ia = 번호[a]

        점수맵 = {}
        for 이름, 행렬 in (("이웃빌림", 프로필),
                          ("무작위해시빌림", 프로필H),
                          ("글몸직접빌림", 글몸행렬)):
            이웃들 = 최근접(행렬, ia, 이웃수)
            빌림 = collections.Counter()
            for j in 이웃들:
                for 목, n in C[어휘[j]].items():
                    빌림[목] += n
            점수맵[이름] = {c: 빌림[c] for c in 후보}

        빌림J = collections.Counter()
        for j in 집합최근접(a, 이웃수):
            for 목, n in C[어휘[j]].items():
                빌림J[목] += n
        점수맵["이웃집합빌림"] = {c: 빌림J[c] for c in 후보}

        점수맵["직접C"] = {c: C[a][c] for c in 후보}
        점수맵["진입차수"] = {c: 진입[c] for c in 후보}
        점수맵["빈도"] = {c: 빈도[c] for c in 후보}

        for 이름 in 팔:
            값 = 점수맵[이름]
            최고 = max(값.values())
            선두 = [c for c, v in 값.items() if v == 최고]
            맞음 = int(최고 > 0 and len(선두) == 1 and 선두[0] == b)
            미시[이름].append(맞음)

    n = max(1, 실행질의)
    보고 = {
        "태그": 태그, "문장": len(문장들), "어휘": V, "질의": 실행질의,
        "연결종": sum(len(v) for v in C.values()),
        "연결합": sum(sum(v.values()) for v in C.values()),
        "우연선%": round(100 / 후보수, 2),
        "미시정확도%": {k: round(100 * sum(v) / n, 2) for k, v in 미시.items()},
    }

    if 실행질의 == 0:
        보고["판정"] = "NO_SCORE_NO_QUERY"
        return 보고

    주력 = "이웃집합빌림"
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
    태그 = "smoke" if 문장수 <= 5000 else "full"
    보고 = 주(문장수, 태그)
    (뿌리 / f"glim3_234_profile_loan_{태그}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장']} 어휘 {보고['어휘']} 연결 {보고['연결종']}종/{보고['연결합']}회")
    print(f"질의 {보고['질의']} 우연선 {보고['우연선%']}%")
    for k, v in 보고["미시정확도%"].items():
        print(f"  {k:14s} {v:6.2f}%")
    print("짝부트 95%:", 보고["짝부트95%"])
    print("최강대조군대비 95%:", 보고["최강대조군대비95%"])
