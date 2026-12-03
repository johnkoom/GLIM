#!/usr/bin/env python3
"""GLIM3 307A: 307P 공용결합 학습식을 새 외부 구간에 무변경 재현한다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import GLIM3_306A_CONTEXT_PROTOTYPE_EXTERNAL_REPLICATION as external_contract
import GLIM3_307P_SHARED_CONTEXT_GLYPH_LOCAL_COUPLING as core


코드판 = "GLIM3_307A_SHARED_COUPLING_EXTERNAL_REPLICATION_V1"
카드 = Path("GLIM3_307A_공유결합학습_외부독립재현카드.md")
캐시 = Path("glim3_307a_external4k_exact_cache.json")
결과 = Path("glim3_307a_shared_coupling_external_replication_results.json")
외부시작 = 3_200_000
고정핵심해시 = "30758F8DB3DE1C3174467623366756E60940DA943F3F0B3BDA409F468CE9BE0A"


def 실행(args):
    actual_core_hash = core.파일해시(Path(core.__file__))
    if actual_core_hash != 고정핵심해시:
        raise RuntimeError(
            f"307P 고정 핵심 실행기 해시 불일치: {actual_core_hash} != {고정핵심해시}"
        )
    external_contract.외부시작 = 외부시작
    core.외부캐시 = 캐시
    payload = core.실행(args)
    development = bool(
        args.train_row_limit or args.test_row_limit or args.query_limit < core.시험질의수
    )
    core_pass = payload["verdict"].endswith("PREFLIGHT_PASS")
    payload["source_code_version"] = payload["code_version"]
    payload["code_version"] = 코드판
    payload["status"] = (
        "INDEPENDENT_REPLICATION_SMOKE" if development
        else "INDEPENDENT_EXTERNAL_REPLICATION"
    )
    payload["verdict"] = (
        "GLIM3_307A_INDEPENDENT_REPLICATION_SMOKE_COMPLETE" if development
        else "GLIM3_307A_SHARED_COUPLING_EXTERNAL_REPLICATION_PASS" if core_pass
        else "GLIM3_307A_SHARED_COUPLING_EXTERNAL_REPLICATION_FAIL"
    )
    payload["provenance"]["source_307p_code_sha256"] = actual_core_hash
    payload["provenance"]["replication_card_sha256"] = core.파일해시(카드)
    payload["provenance"]["replication_runner_sha256"] = core.파일해시(Path(__file__))
    payload["audit"]["replication_contract"] = {
        "only_changed_variable": "external corpus offset 2,800,000 -> 3,200,000",
        "source_307p_formula_unchanged": True,
        "new_external_offset": 외부시작,
        "new_cache": str(캐시.resolve()),
    }
    core.원자저장(payload, Path(args.results))
    return payload


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-row-limit", type=int, default=0)
    p.add_argument("--test-row-limit", type=int, default=0)
    p.add_argument("--query-limit", type=int, default=core.시험질의수)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--force-score-smoke", action="store_true")
    p.add_argument("--results", default=str(결과))
    return p


if __name__ == "__main__":
    result = 실행(parser().parse_args())
    print(json.dumps({
        "verdict": result["verdict"],
        "queries": result["audit"]["executed_queries"],
        "mechanism_gates": result["mechanism"]["gates"],
        "accuracy_percent": result["accuracy_percent"],
        "strongest_control": result["strongest_control"],
        "performance_gates": result["performance_gates"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, default=core.g306.json기본))
