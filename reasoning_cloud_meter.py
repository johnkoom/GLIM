#!/usr/bin/env python3
"""추론 클라우드 측정기 — 비유/농담이 텍스트의 '구름 위치'를 얼마나 옮기는가.

Owner 이론 검증용. 구름의 세 속성을 출력에서 역산한다.
  크기(퍼짐)  = 어휘 다양성 (TTR, 고유어절)
  위치(이동)  = 도메인 밖 어휘 비율 + 두 텍스트 간 어휘 집합 거리
  밀도(집중)  = 상위 어절 점유율

사용:
    python reasoning_cloud_meter.py            # 내장 샘플(A/B) 비교
    python reasoning_cloud_meter.py a.txt b.txt
"""

import re
import sys
from collections import Counter

# 이 프로젝트의 '본토' 어휘 = 기술·판정 도메인.
# 여기 안 걸리는 말이 많을수록 구름이 밖으로 이동한 것.
DOMAIN = {
    "모듈", "단어", "글자", "생성", "후보", "지표", "성능", "측정", "학습", "데이터",
    "구간", "개선", "대조군", "게이트", "통과", "실패", "결과", "실험", "구조", "설계",
    "층위", "확률", "집합", "전이", "문맥", "이웃", "회수", "출력", "입력", "상태",
    "코퍼스", "검증", "재현", "분포", "누적", "압축", "저장", "연산", "주소", "병합",
}

PARTICLES = (
    "으로써", "에서는", "에게서", "이라고", "라고는", "에서도", "까지도",
    "으로", "에서", "에게", "부터", "까지", "보다", "처럼", "이나", "라도",
    "은", "는", "이", "가", "을", "를", "의", "에", "도", "만", "과", "와", "로", "야",
)


def normalize(text):
    """어절 단위로 자르고 조사·기호를 최대한 떼어 비교 가능한 형태로."""
    text = re.sub(r"[^가-힣a-zA-Z0-9\s]", " ", text)
    words = []
    for token in text.split():
        if len(token) > 1:
            for particle in PARTICLES:
                if token.endswith(particle) and len(token) - len(particle) >= 1:
                    token = token[: -len(particle)]
                    break
        if token:
            words.append(token)
    return words


def measure(text, label):
    words = normalize(text)
    counter = Counter(words)
    total = len(words)
    unique = len(counter)
    off_domain = sum(1 for w in words if w not in DOMAIN)
    top5 = sum(c for _, c in counter.most_common(5))
    return {
        "label": label,
        "words": words,
        "vocab": set(words),
        "total": total,
        "unique": unique,
        "ttr": unique / total if total else 0.0,          # 구름 크기
        "off_domain": off_domain / total if total else 0.0,  # 구름 위치(이탈)
        "top5_share": top5 / total if total else 0.0,     # 구름 밀도(집중)
    }


def compare(a, b):
    inter = len(a["vocab"] & b["vocab"])
    union = len(a["vocab"] | b["vocab"])
    jaccard_distance = 1 - inter / union if union else 0.0
    return {
        "jaccard_distance": jaccard_distance,   # 구름 이동 거리
        "b_only": sorted(b["vocab"] - a["vocab"]),
        "a_only": sorted(a["vocab"] - b["vocab"]),
    }


def report(a, b):
    lines = []
    lines.append("=" * 62)
    lines.append("추론 클라우드 측정 — A(비유 없음) vs B(비유 있음)")
    lines.append("=" * 62)
    lines.append(f"{'지표':<28}{'A':>10}{'B':>10}{'차이':>12}")
    lines.append("-" * 62)
    rows = [
        ("어절 수", "total", "{:.0f}"),
        ("고유 어절", "unique", "{:.0f}"),
        ("TTR (구름 크기)", "ttr", "{:.3f}"),
        ("도메인 이탈률 (위치)", "off_domain", "{:.3f}"),
        ("상위5 점유율 (밀도)", "top5_share", "{:.3f}"),
    ]
    for name, key, fmt in rows:
        delta = b[key] - a[key]
        sign = "+" if delta >= 0 else ""
        lines.append(
            f"{name:<28}{fmt.format(a[key]):>10}{fmt.format(b[key]):>10}"
            f"{sign + fmt.format(delta):>12}"
        )
    cmp = compare(a, b)
    lines.append("-" * 62)
    lines.append(f"{'어휘 Jaccard 거리 (이동)':<28}{cmp['jaccard_distance']:>32.3f}")
    lines.append("")
    lines.append(f"B에만 등장한 어휘 {len(cmp['b_only'])}개 (구름이 새로 덮은 영역):")
    lines.append("  " + " ".join(cmp["b_only"][:40]))
    return "\n".join(lines)


SAMPLE_A = """
104는 단어 단위 전이 그래프에서 문맥 이웃을 회수하는 모듈이다. 출력은 다음 단어 후보
집합이다. 반면 101은 글자 단위 자기회귀 생성기다. 두 층위가 다르므로 후보 집합이 글자
확률에 직접 반영되지 않는다. 또한 104의 개선은 tail 구간 recall 2.09%p로 측정됐으나,
이 지표는 BPC나 생성 품질과 직접 연결되지 않는다. 따라서 현재까지 언어 성능 개선은
미측정 상태다.
"""

SAMPLE_B = """
104는 번역 없는 통역사야. 옆에서 다음에 올 단어는 이 32개 중 하나입니다라고 정확하게
말해주는데 101은 한국어를 못 알아들어. 걔는 글자 단위로만 사고하거든. 통역사는 유창한데
듣는 쪽이 다른 주파수인 거지. 그리고 지금 측정한 2.09%p는 통역사의 실력 시험 점수야.
시험은 잘 봤는데 그 실력이 실제 회의에서 쓰인 적은 아직 없어. BPC랑 생성 품질은 회의
결과인데 그건 안 재봤으니까.
"""


def main():
    if len(sys.argv) == 3:
        text_a = open(sys.argv[1], encoding="utf-8").read()
        text_b = open(sys.argv[2], encoding="utf-8").read()
    else:
        text_a, text_b = SAMPLE_A, SAMPLE_B
    a = measure(text_a, "A")
    b = measure(text_b, "B")
    out = report(a, b)
    with open("reasoning_cloud_report.txt", "w", encoding="utf-8") as f:
        f.write(out)
    print("[OK] reasoning_cloud_report.txt")


if __name__ == "__main__":
    main()
