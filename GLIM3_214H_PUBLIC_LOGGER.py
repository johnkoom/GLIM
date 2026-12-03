#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 214H 단방향 Pipe 전용 공개 로그기록기."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import tempfile
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any, Iterable

from GLIM3_214H_PUBLIC_PROTOCOL import (
    MSG_LOG_ACK,
    MSG_LOG_BARRIER,
    MSG_LOG_RECORD,
    MSG_STOP,
    decode_message,
    encode_message,
    stable_json_bytes,
)


def make_log_record(
    writer: int,
    sequence: int,
    opcode: int,
    payload_hex: str,
    metadata: dict[str, Any] | None = None,
) -> bytes:
    """학습기는 이 함수가 만든 메시지를 send-only Pipe에만 쓴다."""
    payload: dict[str, Any] = {
        "writer": int(writer),
        "sequence": int(sequence),
        "opcode": int(opcode),
        "payload_hex": str(payload_hex),
    }
    if metadata is not None:
        payload["metadata"] = metadata
    return encode_message(MSG_LOG_RECORD, payload)


def make_log_barrier(barrier: int) -> bytes:
    return encode_message(MSG_LOG_BARRIER, {"barrier": int(barrier)})


def logger_worker(
    receive_connections: Iterable[Any],
    output_path: str,
    ack_send: Any | None = None,
) -> None:
    """
    여러 send-only 생산자 Pipe를 비우며 NDJSON을 쓴다.

    ACK Pipe는 조정기에게 fsync 완료 번호 1개만 보내며, 학습기에는
    절대 전달하지 않는다.
    """
    active = list(receive_connections)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        stop = False
        while active and not stop:
            for connection in wait(active):
                try:
                    blob = connection.recv_bytes()
                except EOFError:
                    active.remove(connection)
                    continue
                kind, payload = decode_message(blob, public=True)
                if kind not in (MSG_LOG_RECORD, MSG_LOG_BARRIER, MSG_STOP):
                    raise ValueError("logger message kind")
                if kind == MSG_STOP:
                    handle.flush()
                    os.fsync(handle.fileno())
                    stop = True
                    break
                envelope = {"kind": int(kind), "payload": payload}
                handle.write(stable_json_bytes(envelope) + b"\n")
                if kind == MSG_LOG_BARRIER:
                    handle.flush()
                    os.fsync(handle.fileno())
                    if ack_send is not None:
                        ack_send.send_bytes(
                            encode_message(MSG_LOG_ACK, {"barrier": int(payload["barrier"])})
                        )
        handle.flush()
        os.fsync(handle.fileno())
    for connection in active:
        try:
            connection.close()
        except (AttributeError, OSError):
            pass
    if ack_send is not None:
        try:
            ack_send.close()
        except (AttributeError, OSError):
            pass


def logger_selftest() -> dict[str, Any]:
    context = mp.get_context("spawn")
    log_recv, log_send = context.Pipe(duplex=False)
    ack_recv, ack_send = context.Pipe(duplex=False)
    with tempfile.TemporaryDirectory(prefix="glim214h_logger_") as folder:
        output = Path(folder) / "events.ndjson"
        process = context.Process(target=logger_worker, args=((log_recv,), str(output), ack_send))
        process.start()
        log_recv.close()
        ack_send.close()
        log_send.send_bytes(make_log_record(3, 1, 2, "00ff", {"stage": "c0"}))
        log_send.send_bytes(make_log_barrier(7))
        kind, payload = decode_message(ack_recv.recv_bytes())
        if kind != MSG_LOG_ACK or payload != {"barrier": 7}:
            raise AssertionError("logger ack")
        log_send.send_bytes(encode_message(MSG_STOP, {"reason": "selftest"}))
        log_send.close()
        process.join(timeout=10)
        if process.exitcode != 0:
            raise AssertionError(f"logger exit {process.exitcode}")
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        if len(rows) != 2 or rows[0]["payload"]["payload_hex"] != "00ff":
            raise AssertionError("logger rows")
        return {"records": len(rows), "fsync_ack": 1, "exitcode": process.exitcode}


if __name__ == "__main__":
    mp.freeze_support()
    print(json.dumps(logger_selftest(), ensure_ascii=False, sort_keys=True))
