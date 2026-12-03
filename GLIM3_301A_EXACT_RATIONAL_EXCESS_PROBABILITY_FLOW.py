#!/usr/bin/env python3
"""GLIM3 301A: 301P의 확률흐름을 Python 정확유리수로 마지막 재판한다."""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path

import GLIM3_301P_EXCESS_PROBABILITY_FLOW as base


코드판 = "GLIM3_301A_EXACT_RATIONAL_EXCESS_PROBABILITY_FLOW_V1"
카드 = Path("GLIM3_301A_정확유리수_우연초과확률흐름카드.md")
스모크결과 = Path("glim3_301a_exact_rational_excess_probability_flow_smoke.json")
개발결과 = Path("glim3_301a_exact_rational_excess_probability_flow_results.json")


def 정확확률흐름점수(graph, source, candidates, sums, permutation=None):
    profiles = graph["profiles"]
    inverse = graph["inverse"]
    row_sum, column_sum = sums
    output = {candidate: Fraction(0, 1) for candidate in candidates}
    grouped = {candidate: {} for candidate in candidates}
    path_count = 0
    candidate_set = set(candidates)
    for bridge, left in profiles.get(source, {}).items():
        owners = inverse[bridge]
        if len(owners) > 3_000:
            continue
        middle_denominator = column_sum[bridge]
        for donor in owners:
            if donor == source:
                continue
            mapped = permutation.get(donor, donor) if permutation is not None else donor
            mapped_row = profiles.get(mapped, {})
            donor_denominator = row_sum.get(mapped, 0)
            if donor_denominator <= 0:
                continue
            middle = int(profiles[donor][bridge])
            denominator = middle_denominator * donor_denominator
            for candidate in candidate_set & mapped_row.keys():
                numerator = int(left) * middle * int(mapped_row[candidate])
                bucket = grouped[candidate]
                bucket[denominator] = bucket.get(denominator, 0) + numerator
                path_count += 1
    for candidate, buckets in grouped.items():
        output[candidate] = sum(
            (Fraction(numerator, denominator) for denominator, numerator in buckets.items()),
            Fraction(0, 1),
        )
    return output, path_count, 0


def 실행(smoke):
    saved = {
        "scorer": base.확률흐름점수,
        "code": base.코드판,
        "card": base.카드,
        "smoke": base.스모크결과,
        "development": base.개발결과,
        "file": base.__file__,
    }
    try:
        base.확률흐름점수 = 정확확률흐름점수
        base.코드판 = 코드판
        base.카드 = 카드
        base.스모크결과 = 스모크결과
        base.개발결과 = 개발결과
        base.__file__ = str(Path(__file__).resolve())
        result = base.실행(smoke)
    finally:
        base.확률흐름점수 = saved["scorer"]
        base.코드판 = saved["code"]
        base.카드 = saved["card"]
        base.스모크결과 = saved["smoke"]
        base.개발결과 = saved["development"]
        base.__file__ = saved["file"]

    old = result["verdict"]
    if old.endswith("DEVELOPMENT_PASS"):
        result["verdict"] = "GLIM3_301A_EXACT_RATIONAL_EXCESS_PROBABILITY_FLOW_DEVELOPMENT_PASS"
    elif old.startswith("CLOSE_"):
        result["verdict"] = "CLOSE_EXACT_RATIONAL_EXCESS_PROBABILITY_FLOW_BEFORE_SCORE"
    else:
        result["verdict"] = "GLIM3_301A_EXACT_RATIONAL_EXCESS_PROBABILITY_FLOW_DEVELOPMENT_FAIL"
    result["code_version"] = 코드판
    result["arithmetic"] = "PYTHON_FRACTION_EXACT"
    result["scale_bits"] = None
    result["hashes"] = {
        "card_sha256": base.파일해시(카드),
        "code_sha256": base.파일해시(Path(__file__)),
    }
    path = 스모크결과 if smoke else 개발결과
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def 자기시험():
    result = base.자기시험()
    result["exact_fraction"] = str(Fraction(1, 3) + Fraction(1, 6))
    if result["exact_fraction"] != "1/2":
        raise AssertionError(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(자기시험(), ensure_ascii=False))
        raise SystemExit(0)
    result = 실행(args.smoke)
    print(json.dumps({
        "verdict": result["verdict"],
        "mechanism_gates": result["mechanism_gates"],
        "answer_accuracy_opened": result["answer_accuracy_opened"],
        "scored": result["scored"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False))

