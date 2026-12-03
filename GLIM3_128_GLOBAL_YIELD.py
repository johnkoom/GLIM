"""GLIM3 128: global yield of the confirmed T1 rule across the heldout corpus.

127 confirmed precision 89.1% (n=46, Wilson lower 77.0%) for
`은/는 topic subject + object-predicate distance <= 4`, but that number lives
inside a sample built around rows where the rule already fired. What decides
practical value is the GLOBAL yield: how often the rule fires across the whole
heldout region, and what fraction of real events that covers.

Sweeps every finite sentence in [450M, 500M), assigns each to a tier using the
frozen rule, and reports firing counts plus a distance curve. No training, no
annotation, no rule changes — this file only counts.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import GLIM3_118A_PREDICATE_FIRST_LEDGER_PREFLIGHT as a118
import GLIM3_119_RECURRENCE_CERTIFIED_EVENT_LEDGER_PREFLIGHT as s119

QUALIFIED = Path("glim3_117e_qualified_nominal_bases.json")
RESULTS = Path("glim3_128_global_yield_results.json")

T1_MAX_DISTANCE = 4
T2_MAX_DISTANCE = 10
T1_PRECISION = 0.891          # 127 확증값 (인용, 재측정 안 함)
T1_PRECISION_LOW = 0.770      # 127 Wilson 하한
EXPLICIT_EVENT_BASE_RATE = 0.196   # 117G: 명시 S+O 같은사건 75/382

GATES = {"G1_t1_firings": 1000, "G2_estimated_reliable": 900}
DISTANCE_CURVE = (2, 4, 6, 8, 10, 16, 24)


def classify(sentence: str, qualified: set[str]) -> tuple[str, int | None]:
    """봉인된 규칙. (층, 거리) 반환. 규칙 미발동이면 ('NO_FIRE', None)."""
    mentions = a118.mentions(sentence)
    if not mentions:
        return ("NO_FIRE", None)
    predicates = a118.predicate_anchors(sentence, mentions)
    if not predicates:
        return ("NO_FIRE", None)
    predicate_start = predicates[-1].start
    usable = [
        m for m in mentions
        if m.entity in qualified and m.end <= predicate_start
    ]
    subjects = [m for m in usable if m.role == "S"]
    topics = [m for m in usable if m.role == "T"]
    objects = [m for m in usable if m.role == "O"]
    if not objects:
        return ("NO_FIRE", None)
    if len(subjects) == 1 and not topics:
        subject, is_topic = subjects[0], False
    elif not subjects and len(topics) == 1:
        subject, is_topic = topics[0], True
    else:
        return ("NO_FIRE", None)
    later = [o for o in objects if o.start > subject.start]
    if not later:
        return ("NO_FIRE", None)
    object_ = min(later, key=lambda m: m.start)
    if object_.start >= predicate_start:
        return ("NO_FIRE", None)
    distance = predicate_start - object_.end
    if not is_topic:
        return ("T3_abstain_nominative", distance)
    if distance <= T1_MAX_DISTANCE:
        return ("T1_confident", distance)
    if distance <= T2_MAX_DISTANCE:
        return ("T2_ordinary", distance)
    return ("T3_abstain_far", distance)


def run(corpus: Path) -> dict[str, Any]:
    qualified = set(json.loads(QUALIFIED.read_text(encoding="utf-8"))["bases"])
    counts: dict[str, int] = {}
    topic_distance_hist: dict[int, int] = {}
    scanned = 0

    for sentence in s119.iter_sentences(
        corpus, s119.HOLDOUT_START, s119.HOLDOUT_END
    ):
        scanned += 1
        tier_name, distance = classify(sentence, qualified)
        counts[tier_name] = counts.get(tier_name, 0) + 1
        if distance is not None and tier_name.startswith(("T1", "T2")) or (
            tier_name == "T3_abstain_far" and distance is not None
        ):
            bucket = min(distance, 99)
            topic_distance_hist[bucket] = topic_distance_hist.get(bucket, 0) + 1
        if scanned % 100_000 == 0:
            print(f"  scanned={scanned:,} {counts}")

    t1 = counts.get("T1_confident", 0)
    t2 = counts.get("T2_ordinary", 0)
    estimated_reliable = t1 * T1_PRECISION
    estimated_reliable_low = t1 * T1_PRECISION_LOW
    estimated_explicit_events = scanned * EXPLICIT_EVENT_BASE_RATE

    curve = {}
    for limit in DISTANCE_CURVE:
        curve[f"distance_le_{limit}"] = sum(
            n for d, n in topic_distance_hist.items() if d <= limit
        )

    payload = {
        "code_version": "GLIM3_128_GLOBAL_YIELD_V1",
        "rule": "frozen from 127: 은/는 topic + object-predicate distance <= 4",
        "region": [s119.HOLDOUT_START, s119.HOLDOUT_END],
        "scanned_finite_sentences": scanned,
        "tier_counts": counts,
        "t1_firing_rate": t1 / scanned if scanned else None,
        "written_firing_rate": (t1 + t2) / scanned if scanned else None,
        "cited_precision_from_127": T1_PRECISION,
        "estimated_reliable_events": {
            "point": estimated_reliable,
            "lower_from_wilson": estimated_reliable_low,
        },
        "estimated_explicit_events_in_region": estimated_explicit_events,
        "estimated_firing_coverage": {
            "t1_only": (
                t1 / estimated_explicit_events if estimated_explicit_events else None
            ),
            "t1_plus_t2": (
                (t1 + t2) / estimated_explicit_events
                if estimated_explicit_events else None
            ),
            "note": "발동 건수 기준 상한성 덮개율이며 정답률을 반영하지 않음",
        },
        "estimated_reliable_recall_t1": {
            "point": (
                estimated_reliable / estimated_explicit_events
                if estimated_explicit_events else None
            ),
            "lower_from_wilson": (
                estimated_reliable_low / estimated_explicit_events
                if estimated_explicit_events else None
            ),
            "note": "117G 기저율과 127 T1 정밀도 기반 추정치이며 전수 주석이 아님",
        },
        "topic_distance_curve": curve,
        "gates": {
            "G1_t1_firings": t1 >= GATES["G1_t1_firings"],
            "G2_estimated_reliable": (
                estimated_reliable >= GATES["G2_estimated_reliable"]
            ),
        },
        "gate_values": {
            "G1_t1_firings": t1,
            "G2_estimated_reliable": estimated_reliable,
        },
        "gate_thresholds": GATES,
        "claim_boundary": [
            "정밀도는 127 확증값 인용, 이 판에서 재측정하지 않음",
            "발동 덮개율과 정밀도 반영 신뢰 재현율을 분리",
            "신뢰 재현율은 117G 기저율과 127 T1 정밀도 기반 추정치",
            "이 판은 수량만 센다 (학습 0, 주석 0, 규칙 변경 0)",
        ],
    }
    payload["verdict"] = (
        "128_GLOBAL_YIELD_PASS"
        if all(payload["gates"].values())
        else "128_GLOBAL_YIELD_FAIL"
    )
    RESULTS.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    result = run(Path(s119.DEFAULT_CORPUS))
    print(f"\n[128] {result['verdict']}")
    print(f"  훑은 유한문장 {result['scanned_finite_sentences']:,}")
    print("\n  층 분포:")
    for name, n in sorted(
        result["tier_counts"].items(), key=lambda kv: -kv[1]
    ):
        print(f"    {name:26s} {n:8,}  ({n/result['scanned_finite_sentences']:6.2%})")
    est = result["estimated_reliable_events"]
    print(f"\n  T1 발동률 {result['t1_firing_rate']:.3%}")
    print(f"  추정 신뢰 사건 {est['point']:,.0f} "
          f"(하한 {est['lower_from_wilson']:,.0f})")
    coverage = result["estimated_firing_coverage"]
    reliable_recall = result["estimated_reliable_recall_t1"]
    print(f"  추정 발동 덮개율 T1 {coverage['t1_only']:.2%} / "
          f"T1+T2 {coverage['t1_plus_t2']:.2%}")
    print(f"  추정 신뢰 재현율 T1 {reliable_recall['point']:.2%} "
          f"(하한 {reliable_recall['lower_from_wilson']:.2%})")
    print("\n  거리 곡선(누적 발동):")
    for key, n in result["topic_distance_curve"].items():
        print(f"    {key:16s} {n:8,}")
    print()
    for key, ok in result["gates"].items():
        print(f"  {'PASS' if ok else 'FAIL'} {key:22s} "
              f"{result['gate_values'][key]:,.0f} (문턱 {GATES[key]:,})")
