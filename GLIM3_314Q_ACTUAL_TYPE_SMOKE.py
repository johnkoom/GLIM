#!/usr/bin/env python3
"""314Q 실제 경로·자료형·연결장·대조군·선택기 끝단 연기시험."""

from pathlib import Path

import GLIM3_314Q_CONTRASTIVE_CONNECTION_CODE_BODY_TEACHER_CEILING as m


if __name__ == "__main__":
    m.질의수 = 2
    m.결과 = Path("glim3_314q_actual_type_smoke.json")
    result = m.실행()
    required = (
        result["audit"]["matrix"]["positive_entries"] > 0
        and result["audit"]["contrastive_entries"] > 0
        and result["audit"]["address_roundtrip_errors"] == 0
        and result["audit"]["address_collisions"] == 0
        and result["configuration"]["queries"] == 2
    )
    if not required:
        raise AssertionError("314Q 실제자료형 연기시험 실패")
    print({
        "actual_type_smoke": "PASS",
        "queries": result["configuration"]["queries"],
        "vocabulary": result["configuration"]["vocabulary"],
        "positive_entries": result["audit"]["matrix"]["positive_entries"],
        "contrastive_entries": result["audit"]["contrastive_entries"],
        "arms": sorted(result["accuracy_percent"]),
    })
