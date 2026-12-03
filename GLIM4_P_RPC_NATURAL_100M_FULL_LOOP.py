#!/usr/bin/env python3
"""100M scale wrapper over the sealed full-loop implementation."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import psutil

import GLIM4_P_RPC_NATURAL_10M_FULL_LOOP as core


SCHEMA = "GLIM4_P_RPC_NATURAL_100M_FULL_LOOP_V1"
EXPECTED_TRAIN_SHA256 = "ffd7de5437d533242c3c420ddd2ede62990d2f28d9554280cd703472abacffe7"
EXPECTED_50M_RESULT_SHA256 = "b1993bf59285af304d03c37f899aa40127767758e8d2bf669d66ee52a14648c2"
EXPECTED_50M_VERDICT_SHA256 = "54e0ca9b661e0a2ae75931097d10f451d411601c8ce0623a9801a4f3983e7cf7"
EXPECTED_50M_OWNERSHIP_SHA256 = "571398f7700d4a1080ed0f58465c1d9945b778f712c380740d8cd20bf0f137a8"
_original_run_worker = core.run_worker


def fixed_paths_100m(root: Path) -> dict[str, Path]:
    return {
        "packed_code": root / "GLIM4_P_RPC_PACKED_RELATION_BUILDER.py",
        "packed_smoke": root / "GLIM4_P_RPC_PACKED_RELATION_BUILDER_SMOKE_RESULT_20260901.json",
        "one_m_result": root / "GLIM4_P_RPC_NATURAL_50M_FULL_LOOP_RESULT_20260901.json",
        "one_m_rescore": root / "GLIM4_P_RPC_NATURAL_50M_FULL_LOOP_VERDICT_2026-09-01.md",
        "one_m_ownership": root / "GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_50M_RESULT_20260901.json",
    }


def run_worker_100m(args: Any) -> dict[str, Any]:
    payload = _original_run_worker(args)
    payload["schema"] = SCHEMA
    payload["scope"] = "natural 100M scale point with 1M-locked relation weights; matched ownership pending"
    status = payload.get("status")
    if status == "FULL_LOOP_10M_PASS__MATCHED_OWNERSHIP_PENDING":
        payload["status"] = "FULL_LOOP_100M_PASS__MATCHED_OWNERSHIP_PENDING"
    elif status == "FULL_LOOP_10M_RELATION_LOCAL_NEGATIVE__NO_MATCHED_RUN":
        payload["status"] = "FULL_LOOP_100M_RELATION_LOCAL_NEGATIVE__NO_MATCHED_RUN"
    return payload


def verdict_text(payload: dict[str, Any], result_hash: str) -> str:
    scores = payload.get("scores", {})
    deltas = payload.get("deltas_bpc", {})
    supervisor = payload.get("supervisor", {})
    lines = [
        "# GLIM4-P/RPC 자연 100M full-loop 판정",
        "",
        "날짜: 2026-09-01  ",
        f"판정: `{payload.get('status')}`",
        "",
        "## 결과",
        "",
        f"- U BPC: `{scores.get('U', {}).get('bpc')}`",
        f"- D1+D2 BPC: `{scores.get('D1_D2_LOG', {}).get('bpc')}`",
        f"- relation 개선: `{deltas.get('relation')}`",
        f"- OOV BPC: `{scores.get('D1_D2_LOG', {}).get('category', {}).get('oov_word_characters', {}).get('bpc')}`",
        f"- 실패 검사: `{payload.get('failed_gates')}`",
        f"- 최대 메모리: `{supervisor.get('peak_working_set_bytes')}` B",
        f"- 산출물: `{supervisor.get('artifact_bytes')}` B",
        f"- 총 시간: `{supervisor.get('elapsed_seconds')}` s",
        f"- GPU: `{payload.get('gpu_calls')}`",
        "",
        "## 다음",
        "",
        "relation 개선이 양수이고 correctness가 통과한 경우에만 100M matched GLIM 고유성 검사를 연다.",
        "100M 통과도 동일 조건 Transformer 비교 전에는 전체 목표 완료가 아니다.",
        "",
        f"결과 SHA-256: `{result_hash}`",
        "",
    ]
    return "\n".join(lines)


def supervise(args: Any) -> int:
    verdict = args.result.parent / "GLIM4_P_RPC_NATURAL_100M_FULL_LOOP_VERDICT_2026-09-01.md"
    if args.result.exists() or args.artifact_dir.exists() or verdict.exists():
        raise FileExistsError(
            f"refusing overwrite result={args.result} artifacts={args.artifact_dir} verdict={verdict}"
        )
    started = time.perf_counter()
    process = subprocess.Popen(core.worker_command(args))
    ps_process = psutil.Process(process.pid)
    peak = 0
    stop_reason: str | None = None
    while process.poll() is None:
        rss = 0
        try:
            rss += ps_process.memory_info().rss
            for child in ps_process.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        peak = max(peak, rss)
        elapsed = time.perf_counter() - started
        size = core.artifact_bytes(args.artifact_dir)
        if rss > args.max_peak_working_set_bytes:
            stop_reason = "peak_working_set_limit"
        elif elapsed > args.max_wall_seconds:
            stop_reason = "wall_time_limit"
        elif size > args.max_artifact_bytes:
            stop_reason = "artifact_limit"
        if stop_reason:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
            break
        time.sleep(1.0)
    worker_exit = process.wait()
    elapsed = time.perf_counter() - started
    worker_result = args.artifact_dir / "worker_result.json"
    if worker_result.is_file():
        payload = json.loads(worker_result.read_text(encoding="utf-8"))
    else:
        payload = {
            "schema": SCHEMA,
            "status": "FATAL_IMPLEMENTATION",
            "error": "worker result missing",
            "gpu_calls": 0,
            "neural_training_runs": 0,
        }
    size = core.artifact_bytes(args.artifact_dir)
    resource_gates = {
        "peak_working_set": peak <= args.max_peak_working_set_bytes,
        "wall_time": elapsed <= args.max_wall_seconds,
        "artifact_bytes": size <= args.max_artifact_bytes,
    }
    payload["supervisor"] = {
        "worker_exit_code": worker_exit,
        "stop_reason": stop_reason,
        "peak_working_set_bytes": peak,
        "elapsed_seconds": elapsed,
        "artifact_bytes": size,
        "resource_gates": resource_gates,
    }
    if stop_reason or not all(resource_gates.values()):
        payload["status"] = "LOCAL_FAIL_RESOURCE"
    core.write_text_once(args.result, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    result_hash = core.file_sha256(args.result)
    core.write_text_once(verdict, verdict_text(payload, result_hash))
    print(f"[RPC-100M] status={payload['status']}", flush=True)
    print(f"[RPC-100M] result={args.result}", flush=True)
    print(f"[RPC-100M] verdict={verdict}", flush=True)
    return 0 if payload["status"] not in ("FATAL_IMPLEMENTATION", "LOCAL_FAIL_RESOURCE") else 2


def configure() -> None:
    core.__file__ = str(Path(__file__).resolve())
    core.SCHEMA = SCHEMA
    core.TRAIN_SYMBOLS = 100_000_000
    core.TABLE_BITS = 27
    core.EXPECTED_TRAIN_SHA256 = EXPECTED_TRAIN_SHA256
    core.EXPECTED_1M_RESULT_SHA256 = EXPECTED_50M_RESULT_SHA256
    core.EXPECTED_1M_RESCORE_SHA256 = EXPECTED_50M_VERDICT_SHA256
    core.EXPECTED_1M_OWNERSHIP_SHA256 = EXPECTED_50M_OWNERSHIP_SHA256
    core.fixed_paths = fixed_paths_100m
    core.run_worker = run_worker_100m


def main() -> None:
    configure()
    args = core.parse_args()
    if args.worker:
        raise SystemExit(core.worker_entry(args))
    raise SystemExit(supervise(args))


if __name__ == "__main__":
    main()
