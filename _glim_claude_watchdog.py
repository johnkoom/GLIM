#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""클로드 칸 감시견.

GPU 는 한 장이고 순서는 코덱스 → 그록 → 클로드다. 이 스크립트는 남의 학습을
절대 건드리지 않고, GPU 가 완전히 빌 때까지 기다렸다가 내 칸만 띄운다.

    1. `glim_gpu_cli.py status` 를 60초마다 본다
    2. halted 면 즉시 끝낸다 (누군가 탁월을 냈다는 뜻이다)
    3. 학습 프로세스가 하나도 없고 락이 비었을 때만 `start --job 132_claude`
    4. 결과 json 이 생기면 `finish` 로 판정을 올리고 끝낸다

start 자체가 GPU_BUSY / LOCKED 를 다시 확인하므로 경합은 CLI 가 막는다.
이 감시견은 재시도만 한다.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLI = ROOT / "glim_gpu_cli.py"
QUEUE = ROOT / "glim_gpu_queue.json"
JOB = "132_claude"
LOG = ROOT / "_glim_claude_watchdog.log"
POLL = 60
MAX_HOURS = 14


def say(msg: str) -> None:
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def cli(*args: str) -> tuple[int, str]:
    r = subprocess.run(
        [sys.executable, "-X", "utf8", str(CLI), *args],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def queue() -> dict:
    try:
        return json.loads(QUEUE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def main() -> int:
    say(f"감시 시작. 내 칸={JOB}. 남의 학습은 건드리지 않는다.")
    deadline = time.time() + MAX_HOURS * 3600
    started = False
    while time.time() < deadline:
        q = queue()
        job = next((j for j in q.get("jobs", []) if j.get("id") == JOB), None)
        if job is None:
            say("내 칸이 큐에 없다. 끝낸다.")
            return 1

        if q.get("halted"):
            say(f"HALTED: {q.get('halt_reason')}. 학습하지 않고 끝낸다.")
            return 0

        status = job.get("status")
        result = ROOT / str(job.get("result_json") or "")

        if status in ("excellent", "not_excellent", "fail"):
            say(f"이미 판정됨: {status} bpc={job.get('bpc')}. 끝낸다.")
            return 0

        if result.name and result.exists() and status != "running":
            code, out = cli("finish", "--job", JOB, "--json", result.name)
            say(f"finish rc={code} {out.strip()}")
            return 0

        if status in ("pending", "interrupted"):
            code, out = cli("start", "--job", JOB)
            first = out.strip().splitlines()[0] if out.strip() else ""
            if code == 0:
                started = True
                say(f"START 성공: {first}")
            else:
                say(f"대기 (rc={code}) {first[:150]}")
        elif status == "running":
            if result.exists():
                code, out = cli("finish", "--job", JOB, "--json", result.name)
                say(f"finish rc={code} {out.strip()}")
                return 0
            if started:
                say("학습 중…")
        time.sleep(POLL)

    say(f"{MAX_HOURS}시간 넘김. 감시 끝낸다.")
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
