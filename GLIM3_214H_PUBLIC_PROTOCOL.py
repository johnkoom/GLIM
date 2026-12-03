#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 214H 공개 프로세스 통신규약.

이 모듈은 숨은 세계를 만들거나 채점하지 않는다. multiprocessing Pipe가
메시지 경계를 보장하므로, 각 메시지는 1바이트 버전 + 1바이트 종류 +
4바이트 JSON 길이 + 정규 JSON으로 고정한다.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Tuple


PROTOCOL_VERSION = 1
HEADER_BYTES = 6
MAX_PUBLIC_MESSAGE_BYTES = 4 * 1024 * 1024

# 일반 메시지
MSG_READY = 1
MSG_COMMIT = 2
MSG_PUBLIC_WORLD = 3
MSG_PUBLIC_DONE = 4
MSG_ORACLE_REQUEST = 5
MSG_ORACLE_RESULT = 6
MSG_LOG_RECORD = 7
MSG_LOG_BARRIER = 8
MSG_LOG_ACK = 9
MSG_STOP = 10
MSG_ERROR = 11
MSG_HIDDEN_SCORE_REQUEST = 12
MSG_HIDDEN_SCORE_RESULT = 13

# 생성기 제어 통로는 JSON이 아닌 1바이트 명령만 쓴다.
CMD_START = 1
CMD_REVEAL_TO_SCORER = 2
CMD_STOP = 3

# 공개 통로에 존재하면 안 되는 정확한 키 이름들이다. 문자열의 일부분은
# 막지 않아 split_started 같은 공개 상태전이 지표를 허용한다.
FORBIDDEN_PUBLIC_KEYS = frozenset(
    (
        "nonce",
        "nonce_hex",
        "nonce_reveal",
        "truth",
        "shared",
        "split",
        "target_base",
        "partition",
        "partition_index",
        "left",
        "right",
        "logical",
        "logical_address",
    )
)


def stable_json_bytes(value: Any) -> bytes:
    """정렬된 최소 JSON 바이트를 만든다."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _walk_public(value: Any, path: str) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError(f"public key must be str at {path}")
            if key.casefold() in FORBIDDEN_PUBLIC_KEYS:
                raise ValueError(f"hidden key on public channel: {path}.{key}")
            _walk_public(child, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _walk_public(child, f"{path}[{index}]")
        return
    if value is None or isinstance(value, (str, int, bool)):
        return
    raise TypeError(f"non-JSON public value at {path}: {type(value).__name__}")


def assert_public_payload(payload: Any) -> None:
    """공개 통로에 숨은 세계 키나 JSON 밖 객체가 없는지 검사한다."""
    _walk_public(payload, "$")


def encode_message(kind: int, payload: Any, *, public: bool = True) -> bytes:
    if not 0 <= int(kind) <= 255:
        raise ValueError("message kind")
    if public:
        assert_public_payload(payload)
    body = stable_json_bytes(payload)
    if len(body) > MAX_PUBLIC_MESSAGE_BYTES:
        raise ValueError("message too large")
    return bytes((PROTOCOL_VERSION, int(kind))) + len(body).to_bytes(4, "big") + body


def decode_message(blob: bytes, *, public: bool = True) -> Tuple[int, Any]:
    if len(blob) < HEADER_BYTES:
        raise ValueError("short message")
    if blob[0] != PROTOCOL_VERSION:
        raise ValueError("protocol version")
    size = int.from_bytes(blob[2:6], "big")
    if size > MAX_PUBLIC_MESSAGE_BYTES or len(blob) != HEADER_BYTES + size:
        raise ValueError("message length")
    payload = json.loads(blob[6:].decode("utf-8"))
    if public:
        assert_public_payload(payload)
    return int(blob[1]), payload


def protocol_selftest() -> dict[str, Any]:
    payload = {"stage": "c3", "rows": [1, 4, 7], "split_started": 1}
    encoded = encode_message(MSG_LOG_RECORD, payload)
    kind, decoded = decode_message(encoded)
    blocked = 0
    try:
        encode_message(MSG_PUBLIC_WORLD, {"nonce_hex": "00"})
    except ValueError:
        blocked = 1
    if kind != MSG_LOG_RECORD or decoded != payload or not blocked:
        raise AssertionError("public protocol selftest")
    return {"roundtrip": 1, "hidden_key_blocked": blocked, "bytes": len(encoded)}


if __name__ == "__main__":
    print(json.dumps(protocol_selftest(), ensure_ascii=False, sort_keys=True))
