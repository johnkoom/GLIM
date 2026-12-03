#!/usr/bin/env python3
"""GLIM3 317P 실제자료형 8사건/16시험 끝단 연기시험."""

import json
import GLIM3_317P_CCTC_TEACHER_SHARED_BINARY_RELATION_SELECTOR as g317


if __name__ == "__main__":
    result = g317.실행(True)
    if not (
        result["train_events"] == 8
        and result["test_events"] == 16
        and result["first_gradient"] > 0
        and result["predictions"] == 16
        and result["feature_collisions"] == 0
    ):
        raise AssertionError(result)
    print(json.dumps(result, ensure_ascii=False))
