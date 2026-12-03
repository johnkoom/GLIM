#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 214H 숨은 세계 생성기.

공개 Pipe에는 nonce 약속값과 물리 GLIM58로 표현된 공개 일정만
보낸다. nonce 자체는 공개 Pipe로 보내지 않고, 공개 정답기 종료 후
전용 비밀 Pipe로 숨은채점기에만 32바이트를 넘긴다.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from typing import Any, Iterable, Optional

from GLIM3_214H_PUBLIC_PROTOCOL import (
    CMD_REVEAL_TO_SCORER,
    CMD_START,
    CMD_STOP,
    MSG_COMMIT,
    MSG_ERROR,
    MSG_PUBLIC_DONE,
    MSG_PUBLIC_WORLD,
    MSG_READY,
    assert_public_payload,
    encode_message,
    stable_json_bytes,
)


MASK58 = (1 << 58) - 1
PARTITIONS = tuple(
    (
        tuple(sorted((0, first, second))),
        tuple(i for i in range(6) if i not in (0, first, second)),
    )
    for first in range(1, 6)
    for second in range(first + 1, 6)
)


def _derive(nonce: bytes, domain: str, seed: int, world: int, item: int) -> bytes:
    message = f"{domain}|{int(seed)}|{int(world)}|{int(item)}".encode("utf-8")
    return hmac.new(nonce, message, hashlib.sha256).digest()


def _derive_int(nonce: bytes, domain: str, seed: int, world: int, item: int) -> int:
    return int.from_bytes(_derive(nonce, domain, seed, world, item), "big")


def _unique58(nonce: bytes, domain: str, seed: int, world: int, count: int) -> list[int]:
    answer: list[int] = []
    item = 0
    while len(answer) < int(count):
        value = _derive_int(nonce, domain, seed, world, item) & MASK58
        item += 1
        if value and value not in answer:
            answer.append(value)
    return answer


def _shuffle(values: Iterable[int], nonce: bytes, domain: str, seed: int, world: int) -> list[int]:
    result = list(values)
    index = len(result) - 1
    while index > 0:
        draw = _derive_int(nonce, domain, seed, world, index) % (index + 1)
        result[index], result[draw] = result[draw], result[index]
        index -= 1
    return result


def make_hidden_world(
    nonce: bytes,
    seed: int,
    world_number: int,
    partition_index: int,
    symbol_variant: int = 0,
    future_flip: int = 0,
) -> dict[str, Any]:
    """숨은채점기만 읽을 수 있는 완전한 세계를 만든다."""
    if len(nonce) != 32:
        raise ValueError("nonce length")
    if not 0 <= int(partition_index) < len(PARTITIONS):
        raise ValueError("partition index")
    left, right = PARTITIONS[int(partition_index)]
    symbols = _unique58(nonce, f"symbol-{int(symbol_variant)}", seed, world_number, 30)
    return {
        "seed": int(seed),
        "world_number": int(world_number),
        "partition_index": int(partition_index),
        "left": left,
        "right": right,
        "addresses": symbols[0:8],
        "future_contexts": symbols[8:24],
        "target_contexts": symbols[24:28],
        "actions": symbols[28:30],
        "shared": [
            _derive_int(nonce, "truth-shared", seed, world_number, index) & 1
            for index in range(3)
        ],
        "split": [
            _derive_int(nonce, "truth-split", seed, world_number, index) & 1
            for index in range(4)
        ],
        "target_base": [
            _derive_int(nonce, "target-base", seed, world_number, index) & 1
            for index in range(4)
        ],
        "registration": _shuffle(range(6), nonce, "order-register", seed, world_number),
        "future_flip": int(future_flip) & 1,
        "symbol_variant": int(symbol_variant),
    }


def hidden_future_effect(world: dict[str, Any], address_index: int, context_index: int) -> int:
    if int(context_index) < 3:
        value = int(world["shared"][int(context_index)])
    else:
        value = int(world["split"][int(context_index) - 3])
        if int(address_index) in world["right"] or int(address_index) == 7:
            value ^= 1
    return value ^ int(world["future_flip"])


def hidden_target_effect(
    world: dict[str, Any], nonce: bytes, address_index: int, target_index: int, lane: int
) -> int:
    if int(lane) == 0:
        return 0
    if int(lane) == 2:
        return _derive_int(
            nonce,
            "target-random",
            int(world["seed"]),
            int(world["world_number"]),
            int(address_index) * 4 + int(target_index),
        ) & 1
    value = int(world["target_base"][int(target_index)])
    if int(address_index) in world["right"] or int(address_index) == 7:
        value ^= 1
    if int(lane) == 3:
        value ^= 1
    return value


def _future_observations(
    world: dict[str, Any], nonce: bytes, address_indices: list[int], context_index: int
) -> list[dict[str, Any]]:
    order = list(address_indices)
    if int(context_index) == 3:
        order = _shuffle(
            order,
            nonce,
            "order-c3-independent",
            int(world["seed"]),
            int(world["world_number"]),
        )
    records: list[dict[str, Any]] = []
    for address_index in order:
        z = hidden_future_effect(world, int(address_index), int(context_index))
        for start in (0, 1):
            records.append(
                {
                    "op": "future_observe",
                    "stage": f"c{int(context_index)}",
                    "context": int(world["future_contexts"][int(context_index)]),
                    "address": int(world["addresses"][int(address_index)]),
                    "start": int(start),
                    "end": int(start ^ z),
                }
            )
    return records


def _partial_observations(
    world: dict[str, Any], address_index: int, context_indices: Iterable[int]
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for context_index in context_indices:
        z = hidden_future_effect(world, int(address_index), int(context_index))
        for start in (0, 1):
            records.append(
                {
                    "op": "future_observe",
                    "stage": "partial",
                    "context": int(world["future_contexts"][int(context_index)]),
                    "address": int(world["addresses"][int(address_index)]),
                    "start": int(start),
                    "end": int(start ^ z),
                }
            )
    return records


def public_world_schedule(world: dict[str, Any], nonce: bytes) -> dict[str, Any]:
    """세계의 물리 기호와 관측 순서만 남긴 공개 일정을 만든다."""
    records: list[dict[str, Any]] = []
    for address_index in world["registration"]:
        records.append({"op": "register", "address": int(world["addresses"][address_index])})

    founders = (0, min(world["right"]))
    for lane in (1, 2, 3):
        for target_index, context in enumerate(world["target_contexts"]):
            for address_index in founders:
                z = hidden_target_effect(world, nonce, address_index, target_index, lane)
                for start in (0, 1):
                    records.append(
                        {
                            "op": "target_observe",
                            "stage": "target_prelude",
                            "lane": lane,
                            "context": int(context),
                            "address": int(world["addresses"][address_index]),
                            "start": start,
                            "end": start ^ z,
                        }
                    )

    for context_index in range(7):
        records.extend(_future_observations(world, nonce, list(range(6)), context_index))
        records.append(
            {
                "op": "future_close",
                "stage": f"c{context_index}",
                "context": int(world["future_contexts"][context_index]),
            }
        )

    unique_first = _derive_int(
        nonce, "order-new-role", int(world["seed"]), int(world["world_number"]), 0
    ) & 1
    if unique_first:
        records.extend(_partial_observations(world, 6, (0, 3)))
        records.extend(_partial_observations(world, 7, (0, 1)))
    else:
        records.extend(_partial_observations(world, 7, (0, 1)))
        records.extend(_partial_observations(world, 6, (0, 3)))
    records.extend(_partial_observations(world, 7, (3,)))

    payload: dict[str, Any] = {
        "schema": "GLIM3_214H_PUBLIC_WORLD_V1",
        "seed": int(world["seed"]),
        "world": int(world["world_number"]),
        "variant": {
            "symbol": int(world["symbol_variant"]),
            "future_flip": int(world["future_flip"]),
        },
        "actions": [int(value) for value in world["actions"]],
        "records": records,
    }
    assert_public_payload(payload)
    payload["schedule_sha256"] = hashlib.sha256(stable_json_bytes(payload)).hexdigest()
    return payload


def generator_worker(
    public_send: Any,
    control_recv: Any,
    secret_reveal_send: Any,
    mode: str,
    seeds: Iterable[int],
    worlds_per_seed: int = 10,
    fixed_nonce_for_test: Optional[bytes] = None,
) -> None:
    """
    생성기 프로세스 진입점.

    official은 밖에서 준 nonce를 거부한다. 전용 비밀 Pipe는
    CMD_REVEAL_TO_SCORER 후에만 한 번 쓴다.
    """
    try:
        if mode not in ("sacrifice", "official", "selftest"):
            raise ValueError("generator mode")
        if mode == "official" and fixed_nonce_for_test is not None:
            raise ValueError("official nonce injection forbidden")
        nonce = bytes(fixed_nonce_for_test) if fixed_nonce_for_test is not None else secrets.token_bytes(32)
        if len(nonce) != 32:
            raise ValueError("nonce length")
        commitment = hashlib.sha256(nonce).hexdigest()
        public_send.send_bytes(encode_message(MSG_READY, {"role": "hidden_generator"}))
        public_send.send_bytes(encode_message(MSG_COMMIT, {"commitment": commitment}))

        command = control_recv.recv_bytes()
        if command != bytes((CMD_START,)):
            raise RuntimeError("START required")
        world_number = 0
        for seed in seeds:
            for partition_index in range(int(worlds_per_seed)):
                world = make_hidden_world(nonce, int(seed), world_number, partition_index)
                public_send.send_bytes(
                    encode_message(MSG_PUBLIC_WORLD, public_world_schedule(world, nonce))
                )
                world_number += 1
        public_send.send_bytes(
            encode_message(MSG_PUBLIC_DONE, {"worlds": world_number, "commitment": commitment})
        )

        command = control_recv.recv_bytes()
        if command == bytes((CMD_REVEAL_TO_SCORER,)):
            secret_reveal_send.send_bytes(nonce)
        elif command != bytes((CMD_STOP,)):
            raise RuntimeError("REVEAL or STOP required")
    except Exception as exc:
        # 오류문에 nonce나 세계내용을 싣지 않는다.
        public_send.send_bytes(
            encode_message(MSG_ERROR, {"role": "hidden_generator", "error_type": type(exc).__name__})
        )
        raise
    finally:
        try:
            public_send.close()
        except (AttributeError, OSError):
            pass
        try:
            secret_reveal_send.close()
        except (AttributeError, OSError):
            pass


def generator_selftest() -> dict[str, Any]:
    test_secret = bytes(range(32))
    world = make_hidden_world(test_secret, 21480, 0, 0)
    public = public_world_schedule(world, test_secret)
    assert_public_payload(public)
    future_observations = sum(1 for row in public["records"] if row["op"] == "future_observe")
    target_observations = sum(1 for row in public["records"] if row["op"] == "target_observe")
    registrations = sum(1 for row in public["records"] if row["op"] == "register")
    if (registrations, future_observations, target_observations) != (6, 94, 48):
        raise AssertionError("public schedule counts")
    return {
        "commitment": hashlib.sha256(test_secret).hexdigest(),
        "schedule_sha256": public["schedule_sha256"],
        "registrations": registrations,
        "future_observations": future_observations,
        "target_observations": target_observations,
        "public_leak_check": 1,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(generator_selftest(), ensure_ascii=False, sort_keys=True))
