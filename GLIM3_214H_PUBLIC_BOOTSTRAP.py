#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 214H Windows 전용 공개 worker 부트스트랩.

이 파일을 독립 Python 프로세스로 실행하면 숨은 실행기가
``__mp_main__``으로 재수입되지 않는다. stdin/stdout은 항상 4바이트
빅엔디언 길이접두 + payload 한 개의 동기 프레임만 쓴다.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from typing import Any, BinaryIO

from GLIM3_214H_PUBLIC_PROTOCOL import MAX_PUBLIC_MESSAGE_BYTES
from GLIM3_214H_PUBLIC_WORKERS import (
    future_bank_worker,
    future_worker,
    target_bank_worker,
    target_worker,
)


MAX_FRAME_BYTES = MAX_PUBLIC_MESSAGE_BYTES


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < int(size):
        piece = stream.read(int(size) - len(chunks))
        if not piece:
            raise EOFError("framed stream closed")
        chunks.extend(piece)
    return bytes(chunks)


def read_frame(stream: BinaryIO) -> bytes:
    size = int.from_bytes(_read_exact(stream, 4), "big")
    if size <= 0 or size > MAX_FRAME_BYTES:
        raise ValueError("frame length")
    return _read_exact(stream, size)


def write_frame(stream: BinaryIO, payload: bytes) -> None:
    body = bytes(payload)
    if not body or len(body) > MAX_FRAME_BYTES:
        raise ValueError("frame length")
    stream.write(len(body).to_bytes(4, "big"))
    stream.write(body)
    stream.flush()


class FramedStdioConnection:
    """기존 public worker의 ``recv_bytes/send_bytes`` 표면만 제공한다."""

    __slots__ = ("_reader", "_writer")

    def __init__(self, reader: BinaryIO, writer: BinaryIO) -> None:
        self._reader = reader
        self._writer = writer

    def recv_bytes(self) -> bytes:
        return read_frame(self._reader)

    def send_bytes(self, payload: bytes) -> None:
        write_frame(self._writer, payload)

    def close(self) -> None:
        try:
            self._writer.flush()
        except (AttributeError, OSError):
            pass


def run_bank(
    role: str,
    estimator: int,
    action0: int,
    action1: int,
    estimators: tuple[int, ...],
    lanes: int,
) -> None:
    connection = FramedStdioConnection(sys.stdin.buffer, sys.stdout.buffer)
    if role == "future-bank":
        future_bank_worker(connection, estimators)
    elif role == "target-bank":
        target_bank_worker(connection, int(lanes))
    elif role == "future-single":
        future_worker(connection, int(estimator))
    elif role == "target-single":
        target_worker(connection, int(action0), int(action1))
    else:
        raise ValueError("public bank role")


def bootstrap_selftest() -> dict[str, Any]:
    raw = io.BytesIO()
    write_frame(raw, b"\x01abcdefgh")
    write_frame(raw, b"\x02z")
    raw.seek(0)
    first = read_frame(raw)
    second = read_frame(raw)
    if first != b"\x01abcdefgh" or second != b"\x02z":
        raise AssertionError("bootstrap framing")
    imported = sorted(
        name
        for name in sys.modules
        if name.startswith("GLIM3_214H_")
    )
    if any("PREDICTIVE" in name or "HIDDEN" in name for name in imported):
        raise AssertionError("hidden module imported")
    return {"frames": 2, "hidden_imports": 0, "project_modules": imported}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--role",
        choices=("future-bank", "target-bank", "future-single", "target-single"),
    )
    parser.add_argument("--estimator", type=int, default=0)
    parser.add_argument("--estimators", default="0")
    parser.add_argument("--lanes", type=int, default=1)
    parser.add_argument("--action0", type=int, default=1)
    parser.add_argument("--action1", type=int, default=2)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        print(json.dumps(bootstrap_selftest(), ensure_ascii=False, sort_keys=True))
        return
    if args.role is None:
        parser.error("--role is required unless --selftest")
    estimators = tuple(int(value) for value in args.estimators.split(",") if value != "")
    if not estimators:
        parser.error("--estimators must contain at least one lane")
    if args.lanes < 1:
        parser.error("--lanes must be positive")
    run_bank(args.role, args.estimator, args.action0, args.action1, estimators, args.lanes)


if __name__ == "__main__":
    main()
