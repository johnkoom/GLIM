#!/usr/bin/env python3
"""50M matched ownership wrapper over the sealed 10M implementation."""

from __future__ import annotations

import json as standard_json
import subprocess
import time
from pathlib import Path
from typing import Any

import psutil

import GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_10M as core


SCHEMA = "GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_50M_V1"
EXPECTED_SOURCE_RESULT_SHA256 = "b1993bf59285af304d03c37f899aa40127767758e8d2bf669d66ee52a14648c2"
EXPECTED_SOURCE_CODE_SHA256 = "65fbdc78c9b1e47225a3184a752f3713dd1f3112c469b6bb3b6f228ddd4a7fa9"
EXPECTED_SOURCE_ARTIFACT_MANIFEST = "b855c73617dcc5ac2df8aba2caa4b923dac0c5a5679ff8fae2ccba17927142fd"
EXPECTED_TRAIN_SHA256 = "66d66e55954e4b9fbe6685ee3d8b10da94d880beb91bab8c6544488cc03832e3"
SOURCE_STATUS = "FULL_LOOP_50M_PASS__MATCHED_OWNERSHIP_PENDING"
_original_run_worker = core.run_worker


def fixed_input_audit(args: Any) -> dict[str, Any]:
    source_code = args.source_result.parent / "GLIM4_P_RPC_NATURAL_50M_FULL_LOOP.py"
    manifest = core.stable.artifact_manifest(args.source_artifacts)
    source = standard_json.loads(args.source_result.read_text(encoding="utf-8"))
    audit = {
        "cache_sha256": core.common.file_sha256(args.cache),
        "source_result_sha256": core.common.file_sha256(args.source_result),
        "source_code_sha256": core.common.file_sha256(source_code),
        "source_artifact_manifest": manifest,
        "source_status": source.get("status"),
    }
    audit["all_exact"] = bool(
        audit["cache_sha256"] == core.EXPECTED_CACHE_SHA256
        and audit["source_result_sha256"] == EXPECTED_SOURCE_RESULT_SHA256
        and audit["source_code_sha256"] == EXPECTED_SOURCE_CODE_SHA256
        and manifest["manifest_sha256"] == EXPECTED_SOURCE_ARTIFACT_MANIFEST
        and manifest["file_count"] == 20
        and manifest["bytes"] == 1_314_301_959
        and audit["source_status"] == SOURCE_STATUS
    )
    return audit


class JsonAdapter:
    @staticmethod
    def loads(text: str, *args: Any, **kwargs: Any) -> Any:
        value = standard_json.loads(text, *args, **kwargs)
        if isinstance(value, dict) and value.get("status") == SOURCE_STATUS:
            value = dict(value)
            value["status"] = "FULL_LOOP_10M_PASS__MATCHED_OWNERSHIP_PENDING"
        return value

    @staticmethod
    def dumps(value: Any, *args: Any, **kwargs: Any) -> str:
        return standard_json.dumps(value, *args, **kwargs)


def run_worker_50m(args: Any) -> dict[str, Any]:
    original_json = core.json
    core.json = JsonAdapter
    try:
        payload = _original_run_worker(args)
    finally:
        core.json = original_json
    payload["schema"] = SCHEMA
    payload["scope"] = "50M matched native fallback ownership; relation and read weights fixed"
    status = payload.get("status")
    if status == "LOCAL_PASS_NATIVE_Q_OWNERSHIP_10M":
        payload["status"] = "LOCAL_PASS_NATIVE_Q_OWNERSHIP_50M"
    elif status == "LOCAL_FAIL_NATIVE_Q_OWNERSHIP_10M":
        payload["status"] = "LOCAL_FAIL_NATIVE_Q_OWNERSHIP_50M"
    return payload


def verdict_text(payload: dict[str, Any], result_hash: str) -> str:
    ownership = payload.get("ownership", {})
    supervisor = payload.get("supervisor", {})
    lines = [
        "# GLIM4-P/RPC 50M 글림 고유성 비교 판정",
        "",
        "날짜: 2026-09-01  ",
        f"판정: `{payload.get('status')}`",
        "",
        "## 결과",
        "",
        f"- 구현 검사: `{payload.get('implementation_pass')}`",
        f"- GLIM OOV 고유성: `{ownership.get('passed')}`",
        f"- TRUE OOV BPC: `{ownership.get('true_oov_bpc')}`",
        f"- 가장 강한 대조: `{ownership.get('best_control_arm')}`",
        f"- 가장 강한 대조 OOV BPC: `{ownership.get('best_control_oov_bpc')}`",
        f"- TRUE 이득: `{ownership.get('true_gain_bpc_vs_best_control')}`",
        f"- 표 용량과 코드 길이 동일: `{payload.get('cost', {}).get('same_table_capacity')}`",
        f"- 최대 메모리: `{supervisor.get('peak_working_set_bytes')}` B",
        f"- 총 시간: `{supervisor.get('elapsed_seconds')}` s",
        f"- GPU 사용: `{payload.get('gpu_calls')}`",
        f"- CPU 전력: `{payload.get('power', {}).get('status')}`",
        "",
        "## 경계",
        "",
        "품질, 시간, 메모리와 표 용량은 분리했다. CPU 전력은 계측하지 않아 우위를 주장하지 않는다.",
        "50M 통과는 100M 또는 Transformer 우위를 뜻하지 않는다.",
        "",
        f"결과 SHA-256: `{result_hash}`",
        "",
    ]
    return "\n".join(lines)


def supervise(args: Any) -> int:
    verdict = args.result.parent / (
        "GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_50M_SMOKE_VERDICT_2026-09-01.md"
        if args.smoke
        else "GLIM4_P_RPC_NATIVE_Q_OWNERSHIP_50M_VERDICT_2026-09-01.md"
    )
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
        current_artifacts = core.artifact_bytes(args.artifact_dir)
        if rss > args.max_peak_working_set_bytes:
            stop_reason = "peak_working_set_limit"
        elif elapsed > args.max_wall_seconds:
            stop_reason = "wall_time_limit"
        elif current_artifacts > args.max_artifact_bytes:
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
    worker_result_path = args.artifact_dir / "worker_result.json"
    if worker_result_path.is_file():
        payload = standard_json.loads(worker_result_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "schema": SCHEMA,
            "status": "FATAL_IMPLEMENTATION",
            "error": "worker result missing",
            "gpu_calls": 0,
            "neural_training_runs": 0,
        }
    resource_gates = {
        "peak_working_set": peak <= args.max_peak_working_set_bytes,
        "wall_time": elapsed <= args.max_wall_seconds,
        "artifact_bytes": core.artifact_bytes(args.artifact_dir) <= args.max_artifact_bytes,
    }
    payload["supervisor"] = {
        "worker_exit_code": worker_exit,
        "stop_reason": stop_reason,
        "peak_working_set_bytes": peak,
        "elapsed_seconds": elapsed,
        "artifact_bytes": core.artifact_bytes(args.artifact_dir),
        "resource_gates": resource_gates,
    }
    if stop_reason or not all(resource_gates.values()):
        payload["status"] = "LOCAL_FAIL_RESOURCE"
    core.stable.write_text_once(
        args.result, standard_json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    )
    result_hash = core.common.file_sha256(args.result)
    core.stable.write_text_once(verdict, verdict_text(payload, result_hash))
    print(f"[OWNERSHIP-50M] status={payload['status']}", flush=True)
    print(f"[OWNERSHIP-50M] result={args.result}", flush=True)
    print(f"[OWNERSHIP-50M] verdict={verdict}", flush=True)
    return 0 if payload["status"] not in ("FATAL_IMPLEMENTATION", "LOCAL_FAIL_RESOURCE") else 2


def configure() -> None:
    core.__file__ = str(Path(__file__).resolve())
    core.SCHEMA = SCHEMA
    core.FULL_TRAIN_SYMBOLS = 50_000_000
    core.FULL_TABLE_BITS = 26
    core.EXPECTED_SOURCE_RESULT_SHA256 = EXPECTED_SOURCE_RESULT_SHA256
    core.EXPECTED_SOURCE_CODE_SHA256 = EXPECTED_SOURCE_CODE_SHA256
    core.EXPECTED_SOURCE_ARTIFACT_MANIFEST = EXPECTED_SOURCE_ARTIFACT_MANIFEST
    core.EXPECTED_TRAIN_SHA256 = EXPECTED_TRAIN_SHA256
    core.fixed_input_audit = fixed_input_audit
    core.run_worker = run_worker_50m


def main() -> None:
    configure()
    args = core.parse_args()
    if args.worker:
        raise SystemExit(core.worker_entry(args))
    raise SystemExit(supervise(args))


if __name__ == "__main__":
    main()
