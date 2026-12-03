"""GLIM3_233 뼈대장 — 0단계 실측

설계 주장:
  어절의 마지막 음절 글몸에서 슬롯 마스크를 씌우면 문법 기능(격·어미)만 남는다.
  문장의 꼬리코드 열 = 뼈대. 뼈대는 어휘와 독립이므로 종류가 적고,
  처음 보는 문장도 뼈대는 이미 본 것일 확률이 높다.

이 스크립트가 재는 것 (점수 아님, 구조 실측):
  1. 마스크 7종별 꼬리코드 종류 수
  2. 뼈대 종류 수와 상위 K 뼈대의 문장 덮개율
  3. ★ 미본 문장의 뼈대 기지율 — 설계의 생사가 걸린 숫자
  4. 은/는, 을/를이 실제로 같은 코드로 합쳐지는지 확인

마스크는 사람이 고르지 않는다. 58비트 인코딩이 이미 준 초/중/종 슬롯 경계의
부분집합 7개를 전부 놓고 데이터가 고르게 한다.
"""
from __future__ import annotations

import collections
import io
import json
import sys
from pathlib import Path

뿌리 = Path(__file__).resolve().parent
본문경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")

가 = 0xAC00
초성수, 중성수, 종성수 = 19, 21, 28


def 분해(글자: str):
    """한글 음절 → (초성ID, 중성ID, 종성ID). 비한글이면 None."""
    코드 = ord(글자) - 가
    if not (0 <= 코드 < 초성수 * 중성수 * 종성수):
        return None
    종 = 코드 % 종성수
    중 = (코드 // 종성수) % 중성수
    초 = 코드 // (종성수 * 중성수)
    return 초, 중, 종


# 마스크 = 어느 슬롯을 남길지. 인코딩이 준 경계만 쓴다.
마스크들 = {
    "초": (1, 0, 0),
    "중": (0, 1, 0),
    "종": (0, 0, 1),
    "초중": (1, 1, 0),
    "중종": (0, 1, 1),
    "초종": (1, 0, 1),
    "전체": (1, 1, 1),
}


def 꼬리코드(어절: str, 마스크) -> int | None:
    """어절 마지막 음절에 마스크를 씌운 값. 한글로 안 끝나면 None."""
    if not 어절:
        return None
    분 = 분해(어절[-1])
    if 분 is None:
        return None
    초, 중, 종 = 분
    m초, m중, m종 = 마스크
    return ((초 if m초 else 0) * 중성수 * 종성수
            + (중 if m중 else 0) * 종성수
            + (종 if m종 else 0))


def 이형태검사():
    """은/는, 을/를, 이/가가 어느 마스크에서 합쳐지는지."""
    쌍들 = [("은", "는"), ("을", "를"), ("이", "가"), ("과", "와"), ("으로", "로")]
    표 = {}
    for 이름, 마스크 in 마스크들.items():
        합쳐짐 = []
        for a, b in 쌍들:
            if 꼬리코드(a, 마스크) == 꼬리코드(b, 마스크):
                합쳐짐.append(f"{a}/{b}")
        표[이름] = 합쳐짐
    return 표


def 주(문장수: int):
    문장들 = []
    with io.open(본문경로, encoding="utf-8", errors="ignore") as f:
        for 줄 in f:
            줄 = 줄.strip()
            if len(줄) < 10:
                continue
            문장들.append(줄)
            if len(문장들) >= 문장수:
                break

    분할 = int(len(문장들) * 0.8)
    학습, 시험 = 문장들[:분할], 문장들[분할:]

    보고 = {"문장수": len(문장들), "학습": len(학습), "시험": len(시험),
            "이형태합류": 이형태검사(), "마스크별": {}}

    for 이름, 마스크 in 마스크들.items():
        꼬리종 = collections.Counter()
        뼈대카운트 = collections.Counter()
        어절수합 = 0

        def 뼈대만들기(문장):
            코드들 = []
            for 어절 in 문장.split():
                c = 꼬리코드(어절, 마스크)
                if c is not None:
                    코드들.append(c)
            return tuple(코드들)

        for 문장 in 학습:
            뼈 = 뼈대만들기(문장)
            if not 뼈:
                continue
            어절수합 += len(뼈)
            for c in 뼈:
                꼬리종[c] += 1
            뼈대카운트[뼈] += 1

        본뼈대 = set(뼈대카운트)
        기지 = 미지 = 0
        어휘기지 = 어휘미지 = 0
        학습어휘 = set()
        for 문장 in 학습:
            학습어휘.update(문장.split())
        for 문장 in 시험:
            뼈 = 뼈대만들기(문장)
            if not 뼈:
                continue
            if 뼈 in 본뼈대:
                기지 += 1
            else:
                미지 += 1
            # 비교축: 같은 문장의 어휘열이 통째로 본 적 있는가
            if tuple(문장.split()) in 학습어휘:
                어휘기지 += 1
            else:
                어휘미지 += 1

        총 = 기지 + 미지
        상위 = 뼈대카운트.most_common(1000)
        상위덮개 = sum(n for _, n in 상위) / max(1, sum(뼈대카운트.values()))
        보고["마스크별"][이름] = {
            "꼬리코드종류": len(꼬리종),
            "뼈대종류": len(뼈대카운트),
            "학습문장": sum(뼈대카운트.values()),
            "뼈대반복률": round(sum(뼈대카운트.values()) / max(1, len(뼈대카운트)), 3),
            "상위1000뼈대덮개%": round(100 * 상위덮개, 2),
            "미본문장_뼈대기지율%": round(100 * 기지 / max(1, 총), 2),
            "평균어절수": round(어절수합 / max(1, sum(뼈대카운트.values())), 2),
        }

    return 보고


if __name__ == "__main__":
    문장수 = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    보고 = 주(문장수)
    (뿌리 / f"glim3_233_skeleton_probe_{문장수}.json").write_text(
        json.dumps(보고, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"문장 {보고['문장수']} (학습 {보고['학습']} / 시험 {보고['시험']})")
    print("\n이형태 합류:")
    for k, v in 보고["이형태합류"].items():
        print(f"  {k:4s} → {v if v else '없음'}")
    print(f"\n{'마스크':6s} {'꼬리종':>7s} {'뼈대종':>9s} {'반복률':>7s} {'상위1k덮개':>10s} {'미본뼈대기지율':>13s}")
    for k, v in 보고["마스크별"].items():
        print(f"{k:6s} {v['꼬리코드종류']:>7d} {v['뼈대종류']:>9d} "
              f"{v['뼈대반복률']:>7.2f} {v['상위1000뼈대덮개%']:>9.1f}% "
              f"{v['미본문장_뼈대기지율%']:>12.1f}%")
