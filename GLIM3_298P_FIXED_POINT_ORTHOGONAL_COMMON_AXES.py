#!/usr/bin/env python3
"""GLIM3 298P: 297의 축 투영을 원소별 고정소수 정수 나눗셈으로 교정한다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import GLIM3_297P_INTEGER_ALTERNATING_COMMON_AXES as g297


def 고정소수정수직교(raw):
    raw = np.asarray(raw, dtype=np.int64)
    output = np.zeros(raw.shape, dtype=np.int8)
    collapsed = 0
    for column in range(raw.shape[1]):
        vector = raw[:, column].copy()
        for prior in range(column):
            basis = output[:, prior].astype(np.int64)
            denominator = int(basis @ basis)
            if denominator == 0:
                continue
            numerator = int(vector @ basis)
            product = numerator * basis
            projection = np.where(
                product >= 0,
                (product + denominator // 2) // denominator,
                -((-product + denominator // 2) // denominator),
            )
            vector -= projection
        maximum = int(np.max(np.abs(vector))) if len(vector) else 0
        if maximum == 0:
            collapsed += 1
            continue
        scale = max(1, (maximum + 126) // 127)
        output[:, column] = np.clip(np.trunc(vector / scale), -127, 127).astype(np.int8)
    return output, collapsed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    g297.정수직교 = 고정소수정수직교
    g297.결과경로 = Path("glim3_298p_fixed_point_orthogonal_common_axes_results.json")
    g297.스모크경로 = Path("glim3_298p_fixed_point_orthogonal_common_axes_smoke.json")
    result = g297.실행(60_000 if args.smoke else 400_000, args.smoke)
    if args.smoke:
        result["gates"]["S4_beats_297_smoke"] = result["accuracy"]["main"] > 0.24
        result["verdict"] = "SMOKE_PASS" if all(result["gates"].values()) else "SMOKE_FAIL"
    else:
        result["verdict"] = "GLIM3_298P_FIXED_POINT_ORTHOGONAL_COMMON_AXES_PASS" if all(result["gates"].values()) else "GLIM3_298P_FIXED_POINT_ORTHOGONAL_COMMON_AXES_FAIL"
    path = g297.스모크경로 if args.smoke else g297.결과경로
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": result["verdict"], "accuracy": result["accuracy"], "gates": result["gates"], "elapsed_seconds": result["elapsed_seconds"]}, ensure_ascii=False))
