#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 이중-GPU 버스.

버스가 큐에 등록된 정확한 스크립트만 직접 실행하고 실제 학습 PID를 기록한다.

  python glim_gpu_cli.py status
  python glim_gpu_cli.py smoke --job 132_claude --gpu auto
  python glim_gpu_cli.py start --job 131_window --gpu 1
  python glim_gpu_cli.py next
  python glim_gpu_cli.py finish --job 131_window --json glim_130_window_relation_results.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
QUEUE = ROOT / "glim_gpu_queue.json"
LOCK = ROOT / "glim_gpu.lock"
GUARD = ROOT / "glim_gpu.queue.guard"
KST = timezone(timedelta(hours=9))
GPU_SLOTS = {
    0: {"name": "NVIDIA GeForce RTX 3060", "vram_gib": 12, "role": "memory"},
    1: {"name": "NVIDIA GeForce RTX 3060 Ti", "vram_gib": 8, "role": "fast"},
}


def _now() -> str:
    return datetime.now(KST).strftime("%Y-%m-%dT%H:%M:%S+09:00")


def _stamp() -> str:
    return datetime.now(KST).strftime("%Y%m%d_%H%M%S")


def _load() -> dict[str, Any]:
    return json.loads(QUEUE.read_text(encoding="utf-8"))


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        os.replace(tmp, path)
    except PermissionError:
        # Windows readers without FILE_SHARE_DELETE block replace but allow overwrite.
        path.write_text(text, encoding="utf-8")
        tmp.unlink(missing_ok=True)


def _save(q: dict[str, Any]) -> None:
    q["updated"] = _now()
    _write_json_atomic(QUEUE, q)


@contextmanager
def _queue_guard():
    """셋이 동시에 start하는 레이스를 막는 Windows 1-byte lock."""
    GUARD.touch(exist_ok=True)
    fh = GUARD.open("r+b")
    if GUARD.stat().st_size == 0:
        fh.write(b"0")
        fh.flush()
    fh.seek(0)
    try:
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("BUS_BUSY: 다른 에이전트가 큐를 갱신 중") from exc
        yield
    finally:
        if os.name == "nt":
            import msvcrt

            try:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        fh.close()


def _process_snapshot() -> dict[int, dict[str, Any]]:
    if os.name != "nt":
        return {}
    ps = (
        "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new();"
        "$p=Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,Name,CommandLine;"
        "@($p)|ConvertTo-Json -Compress"
    )
    try:
        raw = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps],
            encoding="utf-8",
            errors="replace",
            stderr=subprocess.DEVNULL,
        ).strip()
        rows = json.loads(raw) if raw else []
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError):
        return {}
    if isinstance(rows, dict):
        rows = [rows]
    return {int(row["ProcessId"]): row for row in rows if row.get("ProcessId") is not None}


def _pid_matches(
    processes: dict[int, dict[str, Any]], pid: int | None, script: str | None
) -> bool:
    if not pid or not script or pid not in processes:
        return False
    cmd = str(processes[pid].get("CommandLine") or "").lower()
    return Path(script).name.lower() in cmd


def _trainer_processes(processes: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for row in processes.values():
        name = str(row.get("Name") or "").lower()
        cmd = str(row.get("CommandLine") or "")
        low = cmd.lower()
        if name not in ("python.exe", "pythonw.exe", "python"):
            continue
        if "glim_gpu_cli.py" in low or ".py" not in low:
            continue
        if re.search(r"(?i)(?:^|[\\/\s\"'])glim(?:3)?[_-].*?\.py(?:\s|$|[\"'])", cmd):
            found.append(row)
    return sorted(found, key=lambda x: int(x["ProcessId"]))


def _job(q: dict[str, Any], job_id: str) -> dict[str, Any] | None:
    return next((j for j in q["jobs"] if j["id"] == job_id), None)


def _bpc_from_json(path: Path) -> float | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("verdict", "candidate", "track", "result"):
        block = data.get(key) or {}
        if isinstance(block, dict) and block.get("bpc") is not None:
            return float(block["bpc"])
        metrics = block.get("metrics") if isinstance(block, dict) else None
        if isinstance(metrics, dict) and metrics.get("bpc") is not None:
            return float(metrics["bpc"])
    if data.get("bpc") is not None:
        return float(data["bpc"])
    return None


def _smoke_json_valid(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        bpc = _bpc_from_json(path)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False
    return data.get("smoke") is True and bpc is not None and math.isfinite(bpc)


def _smoke_ready(job: dict[str, Any]) -> bool:
    return not job.get("requires_smoke") or job.get("smoke_status") == "pass"


def _empty_lock(gpu: int) -> dict[str, Any]:
    return {
        "holder": None,
        "pid": None,
        "script": None,
        "job": None,
        "started_at": None,
        "stdout": None,
        "stderr": None,
        "mode": None,
        "gpu": gpu,
    }


def _lock_key(gpu: int) -> str:
    # 옛 에이전트와의 호환을 위해 fast lane은 기존 q["lock"]을 유지한다.
    return "lock" if gpu == 1 else "lock_memory"


def _ensure_locks(q: dict[str, Any]) -> None:
    old = q.get("lock") if isinstance(q.get("lock"), dict) else None
    if old is None:
        q["lock"] = _empty_lock(1)
    else:
        old.setdefault("gpu", 1)
    memory = q.get("lock_memory") if isinstance(q.get("lock_memory"), dict) else None
    if memory is None:
        q["lock_memory"] = _empty_lock(0)
    else:
        memory.setdefault("gpu", 0)


def _locks(q: dict[str, Any]) -> dict[int, dict[str, Any]]:
    _ensure_locks(q)
    return {0: q["lock_memory"], 1: q["lock"]}


def _sync_lock_file(q: dict[str, Any]) -> None:
    active = {
        str(gpu): lock for gpu, lock in _locks(q).items() if lock.get("job")
    }
    if active:
        _write_json_atomic(LOCK, {"version": 2, "locks": active})
    elif LOCK.exists():
        LOCK.unlink()


def _clear_lock(q: dict[str, Any], gpu: int) -> None:
    q[_lock_key(gpu)] = _empty_lock(gpu)
    _sync_lock_file(q)


def _clear_job_lock(q: dict[str, Any], job_id: str) -> None:
    for gpu, lock in list(_locks(q).items()):
        if lock.get("job") == job_id:
            _clear_lock(q, gpu)


def _active_scripts(q: dict[str, Any]) -> set[str]:
    return {
        Path(str(lock.get("script"))).name.lower()
        for lock in _locks(q).values()
        if lock.get("job") and lock.get("script")
    }


def _foreign_trainers(
    q: dict[str, Any], processes: dict[int, dict[str, Any]]
) -> list[dict[str, Any]]:
    expected = _active_scripts(q)
    return [
        row for row in _trainer_processes(processes)
        if not any(name in str(row.get("CommandLine") or "").lower() for name in expected)
    ]


def _select_gpu(q: dict[str, Any], job: dict[str, Any], requested: str) -> int | None:
    locks = _locks(q)
    if requested in ("0", "1"):
        order = [int(requested)]
    else:
        # GPU 0 is the display 3060. Auto stays on 3060 Ti unless the caller
        # pins --gpu 0. Jobs that need >8GB must ask for 0 explicitly.
        if float(job.get("min_vram_gib") or 0) > 8:
            return None
        order = [1]
    return next((gpu for gpu in order if not locks[gpu].get("job")), None)


def _gpu_unavailable_exit(q: dict[str, Any], job: dict[str, Any], requested: str) -> int:
    if requested == "auto" and float(job.get("min_vram_gib") or 0) > 8:
        print(
            "GPU_NEEDS_EXPLICIT_0",
            "display GPU 0 is 3060; pass --gpu 0 only if 12GB is required",
        )
        return 5
    print("GPU_BUSY", {index: lock.get("job") for index, lock in _locks(q).items()})
    return 5


def _json_payload(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _record_result(q: dict[str, Any], job: dict[str, Any], path: Path, bpc: float | None = None) -> bool:
    data = _json_payload(path) or {}
    verdict = data.get("verdict") if isinstance(data.get("verdict"), dict) else {}
    if str(verdict.get("status") or "") == "EARLY_NO_LARGE_SIGNAL":
        early = data.get("early") if isinstance(data.get("early"), dict) else {}
        job["bpc"] = None
        job["gain_vs_xl"] = None
        job["full_50m_verdict"] = None
        job["early_gain_bpc"] = early.get("gain_bpc")
        job["result_json"] = path.name
        job["finished_at"] = _now()
        job["status"] = "early_no_large_signal"
        _clear_job_lock(q, job["id"])
        return False
    if bpc is None:
        bpc = _bpc_from_json(path)
    if bpc is None:
        raise ValueError(f"no bpc in {path}")
    baseline = float(q["exam"]["baseline_bpc"])
    gate = float(q["exam"]["excellence_gain"])
    gain = baseline - bpc
    excellent = bpc < 10 and gain >= gate
    job["bpc"] = bpc
    job["gain_vs_xl"] = gain
    job["result_json"] = path.name
    job["finished_at"] = _now()
    job["status"] = "excellent" if excellent else ("fail" if gain <= 0 else "not_excellent")
    _clear_job_lock(q, job["id"])
    if excellent:
        q["halted"] = True
        q["halt_reason"] = f"{job['id']} BPC {bpc:.4f} gain {gain:+.4f} 탁월"
    return excellent


def _reconcile(q: dict[str, Any], processes: dict[int, dict[str, Any]]) -> list[str]:
    """실제 프로세스를 기준으로 유령 락/유령 running을 정리한다."""
    notes: list[str] = []
    _ensure_locks(q)
    for gpu, lock in list(_locks(q).items()):
        lock_job_id = lock.get("job")
        lock_job = _job(q, lock_job_id) if lock_job_id else None
        live_lock = _pid_matches(processes, lock.get("pid"), lock.get("script"))
        if not lock_job or live_lock:
            continue
        if lock.get("mode") == "smoke":
            smoke = ROOT / str(lock_job.get("smoke_json") or "")
            if smoke.name and _smoke_json_valid(smoke):
                lock_job["smoke_status"] = "pass"
                lock_job["smoke_finished_at"] = _now()
                notes.append(f"RECONCILED_SMOKE_PASS gpu={gpu} {lock_job_id}")
            else:
                lock_job["smoke_status"] = "failed"
                lock_job["smoke_note"] = "smoke PID 소멸, 유효한 smoke JSON 없음."
                lock_job["smoke_finished_at"] = _now()
                notes.append(f"RECONCILED_SMOKE_FAIL gpu={gpu} {lock_job_id}")
            _clear_lock(q, gpu)
        else:
            result = ROOT / str(lock_job.get("result_json") or "")
            bpc = _bpc_from_json(result) if result.name else None
            if bpc is not None:
                _record_result(q, lock_job, result, bpc)
                notes.append(f"RECONCILED_RESULT gpu={gpu} {lock_job_id} BPC={bpc:.4f}")
            else:
                lock_job["status"] = "interrupted"
                lock_job["note"] = "실제 학습 PID 소멸, 결과 없음. 처음부터 재실행 필요."
                lock_job["interrupted_at"] = _now()
                _clear_lock(q, gpu)
                notes.append(f"RECONCILED_INTERRUPTED gpu={gpu} {lock_job_id}")

    trainers = _trainer_processes(processes)
    locked_jobs = {lock.get("job") for lock in _locks(q).values() if lock.get("job")}
    for job in q["jobs"]:
        if job.get("status") != "running" or job.get("id") in locked_jobs:
            continue
        script = str(job.get("script") or "")
        matched = any(Path(script).name.lower() in str(r.get("CommandLine") or "").lower() for r in trainers)
        if not matched:
            job["status"] = "interrupted"
            job["note"] = "큐만 running이고 실제 학습 프로세스 없음."
            job["interrupted_at"] = _now()
            notes.append(f"RECONCILED_ORPHAN {job['id']}")

    foreign = _foreign_trainers(q, processes)
    if foreign:
        desc = [f"{r['ProcessId']}:{Path(str(r.get('CommandLine') or '')).name}" for r in foreign]
        q["bus_error"] = {"at": _now(), "kind": "UNREGISTERED_TRAINER", "processes": desc}
        notes.append("BUS_VIOLATION " + ", ".join(desc))
    else:
        q["bus_error"] = None
    return notes


def _archive_old(path: Path) -> None:
    if not path.exists():
        return
    archived = path.with_name(f"{path.stem}.prestart_{_stamp()}{path.suffix}")
    path.replace(archived)


def _start_job(
    q: dict[str, Any],
    job: dict[str, Any],
    processes: dict[int, dict[str, Any]],
    requested_gpu: str = "auto",
) -> int:
    if q.get("halted"):
        print("HALTED", q.get("halt_reason"))
        return 2
    if job.get("status") not in ("pending", "interrupted"):
        print("JOB_NOT_STARTABLE", job.get("status"))
        return 3
    if not _smoke_ready(job):
        print("SMOKE_REQUIRED", job.get("smoke_status"))
        return 11
    foreign = _foreign_trainers(q, processes)
    if foreign:
        print("UNREGISTERED_TRAINER", [(p["ProcessId"], p.get("CommandLine")) for p in foreign])
        return 4
    gpu = _select_gpu(q, job, requested_gpu)
    if gpu is None:
        return _gpu_unavailable_exit(q, job, requested_gpu)

    script_name = str(job.get("script") or "")
    if not script_name:
        print("NO_SCRIPT", job["id"])
        return 6
    script = (ROOT / script_name).resolve()
    if script.parent != ROOT.resolve() or not script.exists():
        print("INVALID_SCRIPT", script)
        return 7

    result = ROOT / str(job.get("result_json") or "")
    if result.name:
        _archive_old(result)
    stamp = _stamp()
    stdout = ROOT / f"glim_{job['id']}_{stamp}.out.log"
    stderr = ROOT / f"glim_{job['id']}_{stamp}.err.log"
    cmd = [sys.executable, "-X", "utf8", "-u", str(script)]
    cmd.extend(str(x) for x in job.get("args", []))
    env = os.environ.copy()
    env.update({
        "GLIM_GPU_JOB_ID": job["id"],
        "GLIM_GPU_EXPECTED_SCRIPT": script.name,
        "GLIM_GPU_PHYSICAL_INDEX": str(gpu),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PYTHONUTF8": "1",
    })
    flags = 0
    if os.name == "nt":
        flags = (
            subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_NO_WINDOW
        )
    with stdout.open("w", encoding="utf-8") as out, stderr.open("w", encoding="utf-8") as err:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            close_fds=True,
            creationflags=flags,
        )

    job["status"] = "running"
    job["started_at"] = _now()
    job["run_pid"] = proc.pid
    job["gpu"] = gpu
    q[_lock_key(gpu)] = {
        "holder": job["agent"],
        "pid": proc.pid,
        "script": script.name,
        "job": job["id"],
        "started_at": job["started_at"],
        "stdout": stdout.name,
        "stderr": stderr.name,
        "mode": "train",
        "gpu": gpu,
    }
    _sync_lock_file(q)
    _save(q)
    info = GPU_SLOTS[gpu]
    print(
        f"STARTED {job['id']} gpu={gpu} {info['name']} "
        f"pid={proc.pid} script={script.name}"
    )
    print(f"stdout={stdout.name} stderr={stderr.name}")
    return 0


def _start_smoke(
    q: dict[str, Any],
    job: dict[str, Any],
    processes: dict[int, dict[str, Any]],
    requested_gpu: str = "auto",
) -> int:
    if q.get("halted"):
        print("HALTED", q.get("halt_reason"))
        return 2
    if job.get("status") not in ("pending", "interrupted"):
        print("JOB_NOT_SMOKEABLE", job.get("status"))
        return 3
    if not job.get("requires_smoke"):
        print("SMOKE_NOT_REQUIRED", job["id"])
        return 0
    if job.get("smoke_status") == "pass":
        print("SMOKE_ALREADY_PASS", job["id"])
        return 0
    foreign = _foreign_trainers(q, processes)
    if foreign:
        print("UNREGISTERED_TRAINER", [(p["ProcessId"], p.get("CommandLine")) for p in foreign])
        return 4
    gpu = _select_gpu(q, job, requested_gpu)
    if gpu is None:
        return _gpu_unavailable_exit(q, job, requested_gpu)

    script_name = str(job.get("script") or "")
    script = (ROOT / script_name).resolve()
    if not script_name or script.parent != ROOT.resolve() or not script.exists():
        print("INVALID_SCRIPT", script)
        return 7
    smoke_name = str(job.get("smoke_json") or "")
    smoke_path = ROOT / smoke_name
    smoke_args = [str(x) for x in job.get("smoke_args", [])]
    if not smoke_name or not smoke_args:
        print("INVALID_SMOKE_CONTRACT", smoke_name, smoke_args)
        return 12

    _archive_old(smoke_path)
    stamp = _stamp()
    stdout = ROOT / f"glim_{job['id']}_smoke_{stamp}.out.log"
    stderr = ROOT / f"glim_{job['id']}_smoke_{stamp}.err.log"
    cmd = [sys.executable, "-X", "utf8", "-u", str(script), *smoke_args]
    env = os.environ.copy()
    env.update({
        "GLIM_GPU_JOB_ID": job["id"],
        "GLIM_GPU_EXPECTED_SCRIPT": script.name,
        "GLIM_GPU_MODE": "smoke",
        "GLIM_GPU_PHYSICAL_INDEX": str(gpu),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PYTHONUTF8": "1",
    })
    flags = 0
    if os.name == "nt":
        flags = (
            subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_NO_WINDOW
        )
    with stdout.open("w", encoding="utf-8") as out, stderr.open("w", encoding="utf-8") as err:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            close_fds=True,
            creationflags=flags,
        )

    job["smoke_status"] = "running"
    job["smoke_started_at"] = _now()
    job["smoke_pid"] = proc.pid
    job["smoke_gpu"] = gpu
    q[_lock_key(gpu)] = {
        "holder": job["agent"],
        "pid": proc.pid,
        "script": script.name,
        "job": job["id"],
        "started_at": job["smoke_started_at"],
        "stdout": stdout.name,
        "stderr": stderr.name,
        "mode": "smoke",
        "gpu": gpu,
    }
    _sync_lock_file(q)
    _save(q)
    info = GPU_SLOTS[gpu]
    print(
        f"SMOKE_STARTED {job['id']} gpu={gpu} {info['name']} "
        f"pid={proc.pid} script={script.name}"
    )
    print(f"stdout={stdout.name} stderr={stderr.name}")
    return 0


def cmd_status(_: argparse.Namespace) -> int:
    with _queue_guard():
        q = _load()
        processes = _process_snapshot()
        notes = _reconcile(q, processes)
        _save(q)
    exam = q["exam"]
    print(f"halted={q.get('halted')} dual_gpu=True")
    for gpu, lock in _locks(q).items():
        info = GPU_SLOTS[gpu]
        print(
            f"gpu={gpu} role={info['role']} name={info['name']} "
            f"vram={info['vram_gib']}GiB holder={lock.get('holder')} "
            f"job={lock.get('job')} pid={lock.get('pid')} script={lock.get('script')}"
        )
    print(
        f"탁월 BPC <= {float(exam['excellence_bpc']):.4f} "
        f"(gain {float(exam['excellence_gain']):.3f} vs XL {float(exam['baseline_bpc']):.4f})"
    )
    trainers = _trainer_processes(processes)
    print("trainers=" + json.dumps([
        {"pid": p["ProcessId"], "cmd": p.get("CommandLine")} for p in trainers
    ], ensure_ascii=False))
    for note in notes:
        print(note)
    for job in q["jobs"]:
        bpc = job.get("bpc")
        print(
            f"  {job['id']:16} {job['agent']:6} {job['status']:14} "
            f"bpc={bpc if bpc is None else f'{bpc:.4f}'} "
            f"smoke={job.get('smoke_status', '-')}"
        )
    return 8 if q.get("bus_error") else 0


def cmd_start(args: argparse.Namespace) -> int:
    with _queue_guard():
        q = _load()
        processes = _process_snapshot()
        _reconcile(q, processes)
        job = _job(q, args.job)
        if job is None:
            print("UNKNOWN_JOB", args.job)
            return 1
        return _start_job(q, job, processes, args.gpu)


def cmd_smoke(args: argparse.Namespace) -> int:
    with _queue_guard():
        q = _load()
        processes = _process_snapshot()
        _reconcile(q, processes)
        job = _job(q, args.job)
        if job is None:
            print("UNKNOWN_JOB", args.job)
            return 1
        return _start_smoke(q, job, processes, args.gpu)


def cmd_next(_: argparse.Namespace) -> int:
    with _queue_guard():
        q = _load()
        processes = _process_snapshot()
        _reconcile(q, processes)
        job = next((j for j in q["jobs"] if j.get("status") in ("pending", "interrupted")), None)
        if job is None:
            print("NO_PENDING")
            _save(q)
            return 4
        return _start_job(q, job, processes, "auto")


def cmd_finish(args: argparse.Namespace) -> int:
    with _queue_guard():
        q = _load()
        job = _job(q, args.job)
        if job is None:
            print("UNKNOWN_JOB", args.job)
            return 1
        path = Path(args.json)
        if not path.is_absolute():
            path = ROOT / path
        bpc = _bpc_from_json(path)
        if bpc is None:
            print("NO_BPC", path)
            return 2
        excellent = _record_result(q, job, path, bpc)
        _save(q)
    gain = float(q["exam"]["baseline_bpc"]) - bpc
    print(("EXCELLENT" if excellent else "NOT_EXCELLENT"), args.job, f"BPC={bpc:.4f}", f"gain={gain:+.4f}")
    return 10 if excellent else 0


def cmd_claim(_: argparse.Namespace) -> int:
    print("CLAIM_DISABLED: 유령 PID와 스크립트 바꿔치기 때문에 폐기. start --job 만 써.")
    return 2


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p = sub.add_parser("start")
    p.add_argument("--job", required=True)
    p.add_argument("--gpu", choices=("auto", "0", "1"), default="auto")
    p = sub.add_parser("smoke")
    p.add_argument("--job", required=True)
    p.add_argument("--gpu", choices=("auto", "0", "1"), default="auto")
    sub.add_parser("next")
    p = sub.add_parser("finish")
    p.add_argument("--job", required=True)
    p.add_argument("--json", required=True)
    p = sub.add_parser("claim", help="폐기된 옛 명령")
    p.add_argument("--agent")
    p.add_argument("--job")
    p.add_argument("--force", action="store_true")
    args = ap.parse_args()
    try:
        rc = {
            "status": cmd_status,
            "start": cmd_start,
            "smoke": cmd_smoke,
            "next": cmd_next,
            "finish": cmd_finish,
            "claim": cmd_claim,
        }[args.cmd](args)
    except RuntimeError as exc:
        print(str(exc))
        rc = 9
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
