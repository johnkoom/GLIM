#!/usr/bin/env python3
"""315Q 실제 분할·자료형·CCTC·책임파괴·출력가능성 끝단 연기시험."""

from pathlib import Path

import GLIM3_315Q_CCTC_LOSSLESS_SELECTION_DISTILLATION_EVENT_CEILING as m


if __name__ == "__main__":
    m.원시질의상한 = 10
    m.필요사건 = 1
    m.결과 = Path("glim3_315q_actual_type_smoke.json")
    m.사건파일 = Path("glim3_315q_actual_type_smoke_events.json")
    result = m.실행()
    if not (
        result["configuration"]["raw_queries"] == 10
        and result["audit"]["address_roundtrip_errors"] == 0
        and result["audit"]["address_collisions"] == 0
        and len(result["accuracy_percent"]) == 4
    ):
        raise AssertionError("315Q 실제자료형 연기시험 실패")
    print({
        "actual_type_smoke": "PASS",
        "raw_queries": result["configuration"]["raw_queries"],
        "predictable_queries": result["configuration"]["predictable_queries"],
        "teacher_events": result["configuration"]["teacher_events"],
        "arms": sorted(result["accuracy_percent"]),
    })
