#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 214H — 예측빚 공명 부분관측 되가르기 실행기.

숨은 세계/nonce/채점은 이 파일의 부모 프로세스에만 있다.
학습은 GLIM3_214H_PUBLIC_WORKERS.py를 spawn한 별도 프로세스에서 돈다.
"""

import argparse
import ast
import hashlib
import hmac
import itertools
import json
import multiprocessing as mp
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any, Optional

from GLIM3_214H_PUBLIC_CORE import (
    A,
    EV_ABSTAIN,
    EV_BOUND,
    EV_COMPLETE,
    EV_MEMORY_FULL,
    EV_NONE,
    EV_SPLIT_CLOSED,
    EV_SPLIT_STABLE,
    EV_SPLIT_STARTED,
    EV_STATE_BORN,
    MASK58,
    WCROSS_BITS,
    combined_checkpoint_bytes,
    factorial_bounded,
    kt_pair,
    laplace_pair,
    load_future_checkpoint_bytes,
    load_combined_checkpoint,
    load_target_checkpoint_bytes,
    sign_coupling_probe,
)
from GLIM3_214H_PUBLIC_WORKERS import (
    OP_CLOSE,
    OP_EXPORT,
    OP_LOAD,
    OP_OBSERVE,
    OP_QUERY,
    OP_REGISTER,
    OP_RESET,
    OP_SNAPSHOT,
    OP_STOP,
    OP_TARGET_ACTION,
    OP_TARGET_DIRECT,
    OP_TARGET_MIGRATE,
    OP_TARGET_OBSERVE,
    OP_TARGET_STATE,
    future_worker,
    future_bank_worker,
    combined_public_bank_worker,
    target_worker,
    target_bank_worker,
)


BASE = Path(__file__).resolve().parent
CARD = BASE / "GLIM3_214H_예측빚공명_부분관측되가르기_실험카드.md"
CORE = BASE / "GLIM3_214H_PUBLIC_CORE.py"
WORKERS = BASE / "GLIM3_214H_PUBLIC_WORKERS.py"
SEAL = BASE / "GLIM3_214H_SOURCE_SHA256.txt"
CARD_SHA = "890eca2eca4676034f2047b401cd795d7d3cac7cda698de379c893cd6d9d6370"
SACRIFICE_SEED = 21480
OFFICIAL_SEEDS = tuple(range(21481, 21489))


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes() -> dict[str, str]:
    return {
        CORE.name: file_sha(CORE),
        WORKERS.name: file_sha(WORKERS),
        Path(__file__).name: file_sha(Path(__file__).resolve()),
    }


def derive(nonce: bytes, domain: str, seed: int, world: int, item: int) -> bytes:
    message = f"{domain}|{seed}|{world}|{item}".encode("utf-8")
    return hmac.new(nonce, message, hashlib.sha256).digest()


def derive_int(nonce: bytes, domain: str, seed: int, world: int, item: int) -> int:
    return int.from_bytes(derive(nonce, domain, seed, world, item), "big")


def unique58(nonce: bytes, domain: str, seed: int, world: int, count: int) -> list[int]:
    answer: list[int] = []
    item = 0
    while len(answer) < count:
        value = derive_int(nonce, domain, seed, world, item) & MASK58
        item += 1
        if value == 0 or value in answer:
            continue
        answer.append(value)
    return answer


def deterministic_shuffle(values: list[int], nonce: bytes, domain: str, seed: int, world: int) -> list[int]:
    result = list(values)
    index = len(result) - 1
    while index > 0:
        draw = derive_int(nonce, domain, seed, world, index) % (index + 1)
        result[index], result[draw] = result[draw], result[index]
        index -= 1
    return result


def partitions() -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    answer: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for pair in itertools.combinations(range(1, 6), 2):
        left = tuple(sorted((0,) + pair))
        right = tuple(i for i in range(6) if i not in left)
        answer.append((left, right))
    return answer


def make_world(
    nonce: bytes,
    seed: int,
    world_index: int,
    partition_index: int,
    symbol_variant: int = 0,
    future_complement: int = 0,
) -> dict[str, Any]:
    left, right = partitions()[partition_index]
    symbol_domain = f"symbol-{symbol_variant}"
    all_symbols = unique58(nonce, symbol_domain, seed, world_index, 30)
    addresses = all_symbols[0:8]
    future_contexts = all_symbols[8:24]
    target_contexts = all_symbols[24:28]
    actions = all_symbols[28:30]
    shared = [derive_int(nonce, "truth-shared", seed, world_index, i) & 1 for i in range(3)]
    split = [derive_int(nonce, "truth-split", seed, world_index, i) & 1 for i in range(4)]
    target_base = [derive_int(nonce, "target-base", seed, world_index, i) & 1 for i in range(4)]
    registration = deterministic_shuffle(list(range(6)), nonce, "order-register", seed, world_index)
    return {
        "seed": seed,
        "world": world_index,
        "partition_index": partition_index,
        "left": left,
        "right": right,
        "addresses": addresses,
        "future_contexts": future_contexts,
        "target_contexts": target_contexts,
        "actions": actions,
        "shared": shared,
        "split": split,
        "target_base": target_base,
        "registration": registration,
        "future_complement": int(future_complement),
    }


def future_effect(world: dict[str, Any], logical_address: int, context_index: int) -> int:
    if context_index < 3:
        value = int(world["shared"][context_index])
    else:
        value = int(world["split"][context_index - 3])
        if logical_address in world["right"] or logical_address == 7:
            value ^= 1
    return value ^ int(world["future_complement"])


def target_effect(world: dict[str, Any], logical_address: int, target_index: int, lane: int) -> int:
    if lane == 0:
        return 0
    if lane == 2:
        return derive_int(
            bytes.fromhex(world["nonce_hex"]),
            "target-random",
            int(world["seed"]),
            int(world["world"]),
            logical_address * 4 + target_index,
        ) & 1
    value = int(world["target_base"][target_index])
    if logical_address in world["right"] or logical_address == 7:
        value ^= 1
    if lane == 3:
        value ^= 1
    return value


def decode_transition(payload: bytes) -> tuple[int, int, int, int, int, int, int]:
    if len(payload) != 451:
        raise ValueError(f"transition length {len(payload)}")
    event = payload[0]
    sign = int.from_bytes(payload[1:2], "big", signed=True)
    left = int.from_bytes(payload[2:224], "big")
    right = int.from_bytes(payload[224:446], "big")
    current_r = int.from_bytes(payload[446:448], "big")
    proposal_r = int.from_bytes(payload[448:450], "big")
    auxiliary = payload[450]
    return event, sign, left, right, current_r, proposal_r, auxiliary


class FutureClient:
    def __init__(self, context: mp.context.BaseContext, estimator: int = 0) -> None:
        parent, child = context.Pipe(duplex=True)
        self.connection = parent
        self.process = context.Process(target=future_worker, args=(child, int(estimator)))
        self.process.start()

    def _ask(self, payload: bytes) -> bytes:
        if getattr(self, "banked", False):
            payload = getattr(self, "kind_prefix", b"") + bytes((int(self.lane),)) + payload
        self.connection.send_bytes(payload)
        return self.connection.recv_bytes()

    @classmethod
    def bank_view(cls, connection, lane: int, kind_prefix: bytes = b""):
        client = cls.__new__(cls)
        client.connection = connection
        client.process = None
        client.banked = True
        client.lane = int(lane)
        client.kind_prefix = bytes(kind_prefix)
        return client

    def reset(self) -> None:
        if self._ask(bytes((OP_RESET,))) != b"\x00":
            raise RuntimeError("future reset")

    def register(self, address: int) -> tuple[int, int]:
        answer = self._ask(bytes((OP_REGISTER,)) + int(address).to_bytes(8, "big"))
        if len(answer) != 2:
            raise RuntimeError("register response")
        return answer[0], (-1 if answer[1] == 255 else answer[1])

    def observe(self, context: int, address: int, start: int, end: int) -> tuple[Any, ...]:
        request = b"".join(
            (
                bytes((OP_OBSERVE,)),
                int(context).to_bytes(8, "big"),
                int(address).to_bytes(8, "big"),
                bytes((int(start), int(end))),
            )
        )
        answer = self._ask(request)
        if len(answer) != 455:
            raise RuntimeError("observe response")
        row = -1 if answer[1] == 255 else answer[1]
        context_index = -1 if answer[2] == 255 else answer[2]
        return answer[0], row, context_index, answer[3], decode_transition(answer[4:])

    def close(self, context: int) -> tuple[int, int, int, int, int, int, int]:
        return decode_transition(self._ask(bytes((OP_CLOSE,)) + int(context).to_bytes(8, "big")))

    def query(self, context: int, address: int) -> Optional[int]:
        answer = self._ask(
            bytes((OP_QUERY,)) + int(context).to_bytes(8, "big") + int(address).to_bytes(8, "big")
        )
        return None if answer[0] == 255 else int(answer[0])

    def export(self) -> bytes:
        answer = self._ask(bytes((OP_EXPORT,)))
        if len(answer) != 228:
            raise RuntimeError("future export")
        return answer

    def load(self, payload: bytes) -> None:
        if len(payload) != 228 or self._ask(bytes((OP_LOAD,)) + payload) != b"\x00":
            raise RuntimeError("future load")

    def snapshot(self) -> dict[str, list[int]]:
        answer = self._ask(bytes((OP_SNAPSHOT,)))
        if len(answer) != 32:
            raise RuntimeError("future snapshot")
        return {
            "state_live": list(answer[0:8]),
            "state_members": list(answer[8:16]),
            "address_live": list(answer[16:24]),
            "state_slot": list(answer[24:32]),
        }

    def stop(self) -> None:
        if getattr(self, "banked", False):
            return
        try:
            self._ask(bytes((OP_STOP,)))
        finally:
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.terminate()


class TargetClient:
    def __init__(self, context: mp.context.BaseContext, action0: int, action1: int) -> None:
        parent, child = context.Pipe(duplex=True)
        self.connection = parent
        self.process = context.Process(target=target_worker, args=(child, int(action0), int(action1)))
        self.process.start()

    def _ask(self, payload: bytes) -> bytes:
        if getattr(self, "banked", False):
            payload = getattr(self, "kind_prefix", b"") + bytes((int(self.lane),)) + payload
        self.connection.send_bytes(payload)
        return self.connection.recv_bytes()

    @classmethod
    def bank_view(cls, connection, lane: int, kind_prefix: bytes = b""):
        client = cls.__new__(cls)
        client.connection = connection
        client.process = None
        client.banked = True
        client.lane = int(lane)
        client.kind_prefix = bytes(kind_prefix)
        return client

    def reset(self, action0: int, action1: int) -> None:
        request = bytes((OP_RESET,)) + int(action0).to_bytes(8, "big") + int(action1).to_bytes(8, "big")
        if self._ask(request) != b"\x00":
            raise RuntimeError("target reset")

    def observe(self, context: int, row: int, start: int, end: int) -> tuple[int, int, int]:
        request = (
            bytes((OP_TARGET_OBSERVE,))
            + int(context).to_bytes(8, "big")
            + bytes((int(row), int(start), int(end)))
        )
        answer = self._ask(request)
        if len(answer) != 3:
            raise RuntimeError("target observe")
        return int(answer[0]), int(answer[1]), int(answer[2])

    def direct(self, context: int, row: int) -> Optional[int]:
        answer = self._ask(bytes((OP_TARGET_DIRECT,)) + int(context).to_bytes(8, "big") + bytes((row,)))
        return None if answer[0] == 255 else int(answer[0])

    def migrate(self, snapshot: dict[str, list[int]]) -> tuple[int, int]:
        request = bytes((OP_TARGET_MIGRATE,)) + bytes(snapshot["state_live"]) + bytes(snapshot["state_members"])
        answer = self._ask(request)
        return int(answer[0]), int(answer[1])

    def state(self, context: int, slot: int) -> Optional[int]:
        answer = self._ask(bytes((OP_TARGET_STATE,)) + int(context).to_bytes(8, "big") + bytes((slot,)))
        return None if answer[0] == 255 else int(answer[0])

    def action(self, context: int, slot: int, start: int) -> Optional[int]:
        answer = self._ask(
            bytes((OP_TARGET_ACTION,)) + int(context).to_bytes(8, "big") + bytes((slot, start))
        )
        if answer[0] == 255:
            return None
        return int.from_bytes(answer[1:9], "big")

    def export(self) -> bytes:
        answer = self._ask(bytes((OP_EXPORT,)))
        if len(answer) != 59:
            raise RuntimeError("target export")
        return answer

    def load(self, payload: bytes) -> None:
        if len(payload) != 59 or self._ask(bytes((OP_LOAD,)) + payload) != b"\x00":
            raise RuntimeError("target load")

    def stop(self) -> None:
        if getattr(self, "banked", False):
            return
        try:
            self._ask(bytes((OP_STOP,)))
        finally:
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.terminate()


class FutureBank:
    def __init__(self, context: mp.context.BaseContext, estimators: tuple[int, ...]) -> None:
        parent, child = context.Pipe(duplex=True)
        self.connection = parent
        self.process = context.Process(target=future_bank_worker, args=(child, tuple(estimators)))
        self.process.start()
        self.clients = [FutureClient.bank_view(parent, lane) for lane in range(len(estimators))]

    def stop(self) -> None:
        try:
            try:
                self.connection.send_bytes(bytes((255, OP_STOP)))
                self.connection.recv_bytes()
            except (BrokenPipeError, EOFError, OSError):
                pass
        finally:
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.terminate()


class TargetBank:
    def __init__(self, context: mp.context.BaseContext, lane_count: int) -> None:
        parent, child = context.Pipe(duplex=True)
        self.connection = parent
        self.process = context.Process(target=target_bank_worker, args=(child, int(lane_count)))
        self.process.start()
        self.clients = [TargetClient.bank_view(parent, lane) for lane in range(int(lane_count))]

    def stop(self) -> None:
        try:
            try:
                self.connection.send_bytes(bytes((255, OP_STOP)))
                self.connection.recv_bytes()
            except (BrokenPipeError, EOFError, OSError):
                pass
        finally:
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.terminate()


class UnifiedDevelopmentBank:
    """도구 환경의 자식프로세스 제한을 위한 비공식 개발판 전용 은행."""

    def __init__(
        self, context: mp.context.BaseContext, estimators: tuple[int, ...], target_lane_count: int
    ) -> None:
        parent, child = context.Pipe(duplex=True)
        self.connection = parent
        self.process = context.Process(
            target=combined_public_bank_worker,
            args=(child, tuple(estimators), int(target_lane_count)),
        )
        self.process.start()
        self.future_clients = [
            FutureClient.bank_view(parent, lane, b"\x00") for lane in range(len(estimators))
        ]
        self.target_clients = [
            TargetClient.bank_view(parent, lane, b"\x01") for lane in range(int(target_lane_count))
        ]

    def stop(self) -> None:
        try:
            try:
                self.connection.send_bytes(bytes((255, OP_STOP)))
                self.connection.recv_bytes()
            except (BrokenPipeError, EOFError, OSError):
                pass
        finally:
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.terminate()


def combined_from_components(future_payload: bytes, target_payload: bytes) -> bytes:
    future = load_future_checkpoint_bytes(future_payload)
    target = load_target_checkpoint_bytes(target_payload)
    payload = combined_checkpoint_bytes(future, target)
    future_roundtrip, target_roundtrip = load_combined_checkpoint(payload)
    if combined_checkpoint_bytes(future_roundtrip, target_roundtrip) != payload:
        raise AssertionError("combined checkpoint roundtrip")
    return payload


def diagnostic_target_effect(
    future_payload: bytes, target_payload: bytes, address_row: int, target_context: int
) -> Optional[int]:
    future = load_future_checkpoint_bytes(future_payload)
    target = load_target_checkpoint_bytes(target_payload)
    state_slot = int(future.state_slot[address_row])
    if state_slot >= 8:
        return None
    members = int(future.state_members[state_slot])
    have = 0
    answer = 0
    row = 0
    while row < A:
        if (members >> row) & 1:
            value = target.query_address_effect(target_context, row)
            if value is not None:
                if have and int(value) != answer:
                    return None
                have = 1
                answer = int(value)
        row += 1
    return answer if have else None


def logical_groups(snapshot: dict[str, list[int]], logical_rows: dict[int, int]) -> tuple[tuple[int, ...], ...]:
    reverse = {row: logical for logical, row in logical_rows.items()}
    groups: list[tuple[int, ...]] = []
    slot = 0
    while slot < 8:
        if snapshot["state_live"][slot]:
            members: list[int] = []
            row = 0
            mask = int(snapshot["state_members"][slot])
            while row < 8:
                if (mask >> row) & 1:
                    members.append(int(reverse[row]))
                row += 1
            groups.append(tuple(sorted(members)))
        slot += 1
    return tuple(sorted(groups))


def trit_control_partition(future_payload: bytes) -> tuple[tuple[int, ...], ...]:
    future = load_future_checkpoint_bytes(future_payload)
    live_rows = [row for row in range(8) if future.address_live[row]]
    n = len(live_rows)
    current = [0] * n
    best: Optional[tuple[tuple[int, ...], ...]] = None
    best_blocks = 99
    tie = False

    def compatible(block: list[int]) -> bool:
        for context_index in range(16):
            bit = 1 << context_index
            seen_value: Optional[int] = None
            for row in block:
                if future.seen[row] & bit:
                    value = 1 if (future.values[row] & bit) else 0
                    if seen_value is not None and value != seen_value:
                        return False
                    seen_value = value
        return True

    def visit(index: int, maximum: int) -> None:
        nonlocal best, best_blocks, tie
        if index == n:
            block_count = maximum + 1
            blocks = [[] for _ in range(block_count)]
            for i, label in enumerate(current):
                blocks[label].append(live_rows[i])
            if not all(compatible(block) for block in blocks):
                return
            normalized = tuple(sorted(tuple(sorted(block)) for block in blocks))
            if block_count < best_blocks:
                best_blocks = block_count
                best = normalized
                tie = False
            elif block_count == best_blocks and normalized != best:
                tie = True
            return
        upper = maximum + 1
        label = 0
        while label <= upper:
            current[index] = label
            visit(index + 1, max(maximum, label))
            label += 1

    if n == 0:
        return ()
    current[0] = 0
    visit(1, 0)
    if tie or best is None:
        return ()
    return best


def logical_partition_from_rows(
    physical_partition: tuple[tuple[int, ...], ...], logical_rows: dict[int, int]
) -> tuple[tuple[int, ...], ...]:
    reverse = {row: logical for logical, row in logical_rows.items()}
    groups: list[tuple[int, ...]] = []
    for block in physical_partition:
        groups.append(tuple(sorted(reverse[row] for row in block)))
    return tuple(sorted(groups))


def aggregate_only_partition(future_payload: bytes) -> tuple[tuple[int, ...], ...]:
    """주소를 제거한 문맥별 총계만 실제 계산하고, 회원표는 보류한다."""
    future = load_future_checkpoint_bytes(future_payload)
    n0 = [0] * 16
    n1 = [0] * 16
    context_index = 0
    while context_index < 16:
        bit = 1 << context_index
        row = 0
        while row < 8:
            if future.address_live[row] and (future.seen[row] & bit):
                if future.values[row] & bit:
                    n1[context_index] += 1
                else:
                    n0[context_index] += 1
            row += 1
        context_index += 1
    if sum(n0) + sum(n1) == 0:
        raise AssertionError("aggregate control received no public evidence")
    return ()


def deranged_evidence_partition(
    future_payload: bytes, logical_rows: dict[int, int]
) -> tuple[tuple[int, ...], ...]:
    """공개 블록 양쪽의 한 주소씩 증인만 맞바꾼 실제 주소뒤섞기 대조군."""
    physical = trit_control_partition(future_payload)
    if len(physical) != 2 or not physical[0] or not physical[1]:
        return ()
    future = load_future_checkpoint_bytes(future_payload)
    first = int(physical[0][0])
    second = int(physical[1][0])
    future.seen[first], future.seen[second] = future.seen[second], future.seen[first]
    future.values[first], future.values[second] = future.values[second], future.values[first]
    disturbed = trit_control_partition(future.future_checkpoint_bytes())
    return logical_partition_from_rows(disturbed, logical_rows)


def reverse_live_state_slots(future_payload: bytes) -> bytes:
    future = load_future_checkpoint_bytes(future_payload)
    next_live = [0] * 8
    next_members = [0] * 8
    mapping = [0] * 8
    slot = 0
    while slot < 8:
        mapping[slot] = 7 - slot
        if future.state_live[slot]:
            next_live[7 - slot] = 1
            next_members[7 - slot] = int(future.state_members[slot])
        slot += 1
    row = 0
    while row < 8:
        old = int(future.state_slot[row])
        if future.address_live[row] and old < 8:
            future.state_slot[row] = mapping[old]
        row += 1
    future.state_live = next_live
    future.state_members = next_members
    return future.future_checkpoint_bytes()


def feed_context(
    clients: list[FutureClient],
    world: dict[str, Any],
    context_index: int,
    logical_addresses: list[int],
    mode: int,
    path_counter: list[int],
    reload_client: Optional[FutureClient] = None,
    checkpoint_after_first_complete: bool = False,
) -> tuple[list[tuple[Any, ...]], tuple[int, ...], Optional[bytes]]:
    order = list(logical_addresses)
    if context_index == 3:
        order = deterministic_shuffle(
            order,
            bytes.fromhex(world["nonce_hex"]),
            f"order-c3-independent-{mode}",
            world["seed"],
            world["world"],
        )
    elif mode == 2:
        order = list(reversed(order))
    elif mode == 3:
        order = deterministic_shuffle(
            order,
            bytes.fromhex(world["nonce_hex"]),
            f"order-context-{context_index}",
            world["seed"],
            world["world"],
        )
    documents: list[tuple[int, int]] = []
    if mode == 1:
        for start in (0, 1):
            for logical in order:
                documents.append((logical, start))
    else:
        roots = (1, 0) if mode == 2 else (0, 1)
        for logical in order:
            for start in roots:
                documents.append((logical, start))
    transitions: list[tuple[Any, ...]] = []
    saved: Optional[bytes] = None
    completed_addresses = 0
    reload_started = reload_client is not None and not checkpoint_after_first_complete
    document_index = 0
    for logical, start in documents:
        z = future_effect(world, logical, context_index)
        context_value = int(world["future_contexts"][context_index])
        address_value = int(world["addresses"][logical])
        answers = [client.observe(context_value, address_value, start, start ^ z) for client in clients]
        if any(answer != answers[0] for answer in answers[1:]):
            raise AssertionError("target lane changed future path")
        canonical_boundary = answers[0][0] == EV_COMPLETE and (
            mode != 1 or document_index == len(documents) - 1
        )
        if canonical_boundary:
            checkpoints = [client.export() for client in clients]
            if any(payload != checkpoints[0] for payload in checkpoints[1:]):
                raise AssertionError("target lane changed future checkpoint")
        if reload_client is not None and reload_started:
            reload_answer = reload_client.observe(context_value, address_value, start, start ^ z)
            if reload_answer != answers[0]:
                raise AssertionError("reload suffix mismatch")
            if canonical_boundary and reload_client.export() != clients[0].export():
                raise AssertionError("reload completed checkpoint mismatch")
        path_counter[0] += 1
        transitions.append(answers[0])
        if answers[0][0] == EV_COMPLETE:
            completed_addresses += 1
            if checkpoint_after_first_complete and completed_addresses == 1:
                saved = clients[0].export()
                if reload_client is not None:
                    reload_client.load(saved)
                    reload_started = True
        document_index += 1
    closes = [client.close(int(world["future_contexts"][context_index])) for client in clients]
    if any(answer != closes[0] for answer in closes[1:]):
        raise AssertionError("target lane changed close")
    close_checkpoints = [client.export() for client in clients]
    if any(payload != close_checkpoints[0] for payload in close_checkpoints[1:]):
        raise AssertionError("target lane changed close checkpoint")
    if reload_client is not None and reload_started:
        reload_close = reload_client.close(int(world["future_contexts"][context_index]))
        if reload_close != closes[0] or reload_client.export() != clients[0].export():
            raise AssertionError("reload close mismatch")
    return transitions, closes[0], saved


def feed_partial_trit(
    clients: list[FutureClient],
    world: dict[str, Any],
    logical: int,
    context_index: int,
    path_counter: list[int],
    reload_client: Optional[FutureClient] = None,
) -> tuple[Any, ...]:
    z = future_effect(world, logical, context_index)
    final: tuple[Any, ...] = ()
    for start in (0, 1):
        answers = [
            client.observe(
                int(world["future_contexts"][context_index]),
                int(world["addresses"][logical]),
                start,
                start ^ z,
            )
            for client in clients
        ]
        if any(answer != answers[0] for answer in answers[1:]):
            raise AssertionError("partial target-lane path mismatch")
        if answers[0][0] == EV_COMPLETE:
            checkpoints = [client.export() for client in clients]
            if any(payload != checkpoints[0] for payload in checkpoints[1:]):
                raise AssertionError("partial target-lane checkpoint mismatch")
        if reload_client is not None:
            reload_answer = reload_client.observe(
                int(world["future_contexts"][context_index]),
                int(world["addresses"][logical]),
                start,
                start ^ z,
            )
            if reload_answer != answers[0]:
                raise AssertionError("partial reload mismatch")
            if answers[0][0] == EV_COMPLETE and reload_client.export() != clients[0].export():
                raise AssertionError("partial completed checkpoint mismatch")
        path_counter[0] += 1
        final = answers[0]
    return final


def run_main_world(
    nonce: bytes,
    seed: int,
    world_number: int,
    partition_index: int,
    futures: list[FutureClient],
    targets: list[TargetClient],
    reload_future: FutureClient,
    reload_target: TargetClient,
) -> dict[str, Any]:
    world = make_world(nonce, seed, world_number, partition_index)
    world["nonce_hex"] = nonce.hex()
    for client in futures:
        client.reset()
    reload_future.reset()
    for client in targets:
        client.reset(int(world["actions"][0]), int(world["actions"][1]))
    reload_target.reset(int(world["actions"][0]), int(world["actions"][1]))

    logical_rows: dict[int, int] = {}
    for logical in world["registration"]:
        answers = [client.register(int(world["addresses"][logical])) for client in futures]
        if any(answer != answers[0] for answer in answers[1:]):
            raise AssertionError("register lane mismatch")
        if answers[0][0] != 1:
            raise AssertionError("register failed")
        logical_rows[int(logical)] = int(answers[0][1])

    left_founder = 0
    right_founder = min(world["right"])
    founders = (left_founder, right_founder)
    for lane in (1, 2, 3):
        for target_index, context_value in enumerate(world["target_contexts"]):
            for logical in founders:
                z = target_effect(world, logical, target_index, lane)
                row = logical_rows[logical]
                for start in (0, 1):
                    event, _, _ = targets[lane].observe(int(context_value), row, start, start ^ z)
                    if event not in (2, 3):
                        raise AssertionError("target prelude")

    path_counter = [0]
    early_future = 0
    early_target = 0
    initial_birth = 0
    split_started = 0
    split_closed = 0
    split_stable = 0
    trit_early_merge = 0
    trit_final_split = 0
    reload_active = False
    first_c3_future: Optional[bytes] = None
    first_c3_target: Optional[bytes] = None

    for context_index in range(7):
        transitions, close_transition, saved = feed_context(
            futures,
            world,
            context_index,
            list(range(6)),
            0,
            path_counter,
            reload_future if (reload_active or context_index == 3) else None,
            checkpoint_after_first_complete=(context_index == 3),
        )
        for answer in transitions:
            event = int(answer[4][0])
            split_started += int(event == EV_SPLIT_STARTED)
            split_stable += int(event == EV_SPLIT_STABLE)
        initial_birth += int(close_transition[0] == EV_STATE_BORN and context_index == 2)
        split_closed += int(close_transition[0] == EV_SPLIT_CLOSED and context_index == 3)
        split_stable += int(close_transition[0] == EV_SPLIT_STABLE)

        if context_index == 1:
            trit_early_merge = int(len(trit_control_partition(futures[0].export())) == 1)
            nonfounders = [logical for logical in range(6) if logical not in founders]
            for logical in nonfounders:
                for query_context in (0, 1):
                    for _start in (0, 1):
                        if futures[0].query(
                            int(world["future_contexts"][query_context]),
                            int(world["addresses"][logical]),
                        ) is None:
                            early_future += 1
                for target_context in world["target_contexts"]:
                    if diagnostic_target_effect(
                        futures[0].export(), targets[1].export(), logical_rows[logical], int(target_context)
                    ) is None:
                        early_target += 1
        if context_index == 2:
            for logical in range(6):
                for target_context in world["target_contexts"]:
                    if diagnostic_target_effect(
                        futures[0].export(), targets[1].export(), logical_rows[logical], int(target_context)
                    ) is None:
                        early_target += 1
        if context_index == 3:
            trit_final_split = int(len(trit_control_partition(futures[0].export())) == 2)
            for logical in range(6):
                for target_context in world["target_contexts"]:
                    if diagnostic_target_effect(
                        futures[0].export(), targets[1].export(), logical_rows[logical], int(target_context)
                    ) is None:
                        early_target += 1
            if saved is None:
                raise AssertionError("missing first c3 checkpoint")
            first_c3_future = saved
            first_c3_target = targets[1].export()
            reload_target.load(first_c3_target)
            reload_active = True
            if reload_target.export() != first_c3_target:
                raise AssertionError("first c3 target reload")

    if initial_birth != 1 or split_started != 1 or split_closed != 1 or split_stable != 1:
        raise AssertionError("birth/split schedule")

    unique_first = derive_int(nonce, "order-new-role", seed, world_number, 0) & 1
    binds = 0
    ambiguous_abstain = 0
    if unique_first:
        for ci in (0, 3):
            answer = feed_partial_trit(futures, world, 6, ci, path_counter, reload_future)
            binds += int(answer[4][0] == EV_BOUND)
        for ci in (0, 1):
            answer = feed_partial_trit(futures, world, 7, ci, path_counter, reload_future)
    else:
        for ci in (0, 1):
            answer = feed_partial_trit(futures, world, 7, ci, path_counter, reload_future)
        for ci in (0, 3):
            answer = feed_partial_trit(futures, world, 6, ci, path_counter, reload_future)
            binds += int(answer[4][0] == EV_BOUND)
    logical_rows[6] = load_future_checkpoint_bytes(futures[0].export()).find_address(int(world["addresses"][6]))
    logical_rows[7] = load_future_checkpoint_bytes(futures[0].export()).find_address(int(world["addresses"][7]))
    for target_context in world["target_contexts"]:
        if diagnostic_target_effect(
            futures[0].export(), targets[1].export(), logical_rows[7], int(target_context)
        ) is None:
            ambiguous_abstain += 1
    answer = feed_partial_trit(futures, world, 7, 3, path_counter, reload_future)
    binds += int(answer[4][0] == EV_BOUND)

    snapshot = futures[0].snapshot()
    groups = logical_groups(snapshot, logical_rows)
    expected_groups = tuple(
        sorted((tuple(sorted(world["left"] + (6,))), tuple(sorted(world["right"] + (7,)))))
    )
    if groups != expected_groups or binds != 2:
        raise AssertionError(f"binding mismatch {groups} {expected_groups} binds={binds}")
    public_final_future = futures[0].export()
    aggregate_partition = aggregate_only_partition(public_final_future)
    deranged_partition = deranged_evidence_partition(public_final_future, logical_rows)

    direct_positive = 0
    for logical in founders:
        row = logical_rows[logical]
        for context_value in world["target_contexts"]:
            direct_positive += int(targets[1].direct(int(context_value), row) is not None)
    if direct_positive != 8:
        raise AssertionError("founder direct support")

    for lane in (1, 3):
        event, count = targets[lane].migrate(snapshot)
        if event != EV_BOUND or count != 2:
            raise AssertionError("target migration")
    reload_event, reload_count = reload_target.migrate(snapshot)
    if reload_event != EV_BOUND or reload_count != 2 or reload_target.export() != targets[1].export():
        raise AssertionError("target migration reload mismatch")

    support = 0
    actions = 0
    opposite_difference = 0
    support_addresses = [logical for logical in range(6) if logical not in founders] + [6, 7]
    for logical in support_addresses:
        row = logical_rows[logical]
        slot = snapshot["state_slot"][row]
        for target_index, context_value in enumerate(world["target_contexts"]):
            expected = target_effect(world, logical, target_index, 1)
            observed = targets[1].state(int(context_value), int(slot))
            if observed == expected:
                support += 1
            start = derive_int(nonce, "target-query-start", seed, world_number, logical * 4 + target_index) & 1
            original_action = targets[1].action(int(context_value), int(slot), start)
            opposite_action = targets[3].action(int(context_value), int(slot), start)
            expected_action = int(world["actions"][start ^ expected])
            if original_action == expected_action:
                actions += 1
            opposite_expected = int(world["actions"][start ^ (expected ^ 1)])
            if opposite_action == opposite_expected:
                actions += 1
            if original_action != opposite_action:
                opposite_difference += 1

    # 목표기호와 행동기호만 독립 U58 전단사한 판. 미래회원표는 그대로 읽는다.
    u58_world = make_world(nonce, seed, world_number, partition_index, symbol_variant=1)
    u58_world["nonce_hex"] = nonce.hex()
    targets[0].reset(int(u58_world["actions"][0]), int(u58_world["actions"][1]))
    for target_index, context_value in enumerate(u58_world["target_contexts"]):
        for logical in founders:
            z = target_effect(u58_world, logical, target_index, 1)
            row = logical_rows[logical]
            for start in (0, 1):
                targets[0].observe(int(context_value), row, start, start ^ z)
    u58_event, u58_count = targets[0].migrate(snapshot)
    if u58_event != EV_BOUND or u58_count != 2:
        raise AssertionError("target U58 migration")
    target_u58_effect = 0
    target_u58_action = 0
    for logical in support_addresses:
        row = logical_rows[logical]
        slot = int(snapshot["state_slot"][row])
        for target_index, context_value in enumerate(u58_world["target_contexts"]):
            expected = target_effect(u58_world, logical, target_index, 1)
            target_u58_effect += int(targets[0].state(int(context_value), slot) == expected)
            start = derive_int(nonce, "target-u58-start", seed, world_number, logical * 4 + target_index) & 1
            expected_action = int(u58_world["actions"][start ^ expected])
            target_u58_action += int(targets[0].action(int(context_value), slot, start) == expected_action)

    before_memory = combined_from_components(futures[0].export(), targets[1].export())
    ninth_candidates = unique58(nonce, "symbol-ninth", seed, world_number, 32)
    ninth = next(value for value in ninth_candidates if value not in set(world["addresses"]))
    memory_answer = futures[0].observe(
        int(world["future_contexts"][0]), int(ninth), 0, future_effect(world, 0, 0)
    )
    after_memory = combined_from_components(futures[0].export(), targets[1].export())
    memory_full = int(memory_answer[0] == EV_MEMORY_FULL and before_memory == after_memory)

    return {
        "seed": seed,
        "world": world_number,
        "partition": partition_index,
        "registrations": 6,
        "future_docs": path_counter[0],
        "path_equal": path_counter[0],
        "early_future": early_future,
        "early_target": early_target + ambiguous_abstain,
        "initial_birth": initial_birth,
        "split_started": split_started,
        "split_closed": split_closed,
        "split_stable": split_stable,
        "binds": binds,
        "groups": groups,
        "direct_positive": direct_positive,
        "support": support,
        "actions": actions,
        "opposite_difference": opposite_difference,
        "target_u58_effect": target_u58_effect,
        "target_u58_action": target_u58_action,
        "memory_full": memory_full,
        "checkpoint_reload": int(
            reload_future.export() == futures[0].export()
            and reload_target.export() == targets[1].export()
        ),
        "trit_early_merge": trit_early_merge,
        "trit_final_split": trit_final_split,
        "aggregate_exact": int(aggregate_partition == expected_groups),
        "aggregate_abstain": int(aggregate_partition == ()),
        "deranged_exact": int(deranged_partition == expected_groups),
        "future_checkpoint_sha": hashlib.sha256(futures[0].export()).hexdigest(),
        "combined_checkpoint_sha": hashlib.sha256(after_memory).hexdigest(),
    }


def run_laplace_world(world: dict[str, Any], client: FutureClient) -> dict[str, int]:
    client.reset()
    for logical in world["registration"]:
        client.register(int(world["addresses"][logical]))
    initial = 0
    final = 0
    path = [0]
    for context_index in range(7):
        transitions, close_transition, _ = feed_context(
            [client], world, context_index, list(range(6)), 0, path
        )
        initial += int(close_transition[0] == EV_STATE_BORN and context_index == 2)
        for answer in transitions:
            final += int(answer[4][0] == EV_SPLIT_STABLE)
        final += int(close_transition[0] == EV_SPLIT_STABLE)
    return {"initial": initial, "final_split": final}


def run_variant_future(
    nonce: bytes,
    seed: int,
    world_number: int,
    partition_index: int,
    client: FutureClient,
    symbol_variant: int,
    future_complement: int,
    order_mode: int,
    state_slot_reverse: int = 0,
) -> tuple[tuple[int, ...], ...]:
    world = make_world(
        nonce, seed, world_number, partition_index, symbol_variant, future_complement
    )
    world["nonce_hex"] = nonce.hex()
    client.reset()
    logical_rows: dict[int, int] = {}
    registration = list(world["registration"])
    if order_mode == 2:
        registration.reverse()
    elif order_mode == 3:
        registration = deterministic_shuffle(registration, nonce, "variant-register", seed, world_number)
    for logical in registration:
        _, row = client.register(int(world["addresses"][logical]))
        logical_rows[logical] = row
    path = [0]
    for context_index in range(7):
        feed_context([client], world, context_index, list(range(6)), order_mode, path)
        if state_slot_reverse and context_index == 2:
            client.load(reverse_live_state_slots(client.export()))
    for logical, contexts in ((6, (0, 3)), (7, (0, 1, 3))):
        for context_index in contexts:
            feed_partial_trit([client], world, logical, context_index, path)
        logical_rows[logical] = load_future_checkpoint_bytes(client.export()).find_address(
            int(world["addresses"][logical])
        )
    return logical_groups(client.snapshot(), logical_rows)


def run_crossing_challenge(
    nonce: bytes, seed: int, client: FutureClient, fixed_client: FutureClient
) -> dict[str, int]:
    exact = 0
    fixed_fail = 0
    plates = 0
    for m in (4, 5, 6):
        expected = {4: 5, 5: 4, 6: 3}[m]
        for gap_count in (0, 1, 2):
            plates += 1
            client.reset()
            fixed_client.reset()
            addresses = unique58(nonce, f"cross-address-{m}-{gap_count}", seed, 0, m)
            contexts = unique58(nonce, f"cross-context-{m}-{gap_count}", seed, 0, expected + gap_count)
            for address in addresses:
                client.register(address)
                fixed_client.register(address)
            completed = 0
            first_birth = 0
            fixed_birth = 0
            context_cursor = 0
            while completed < expected:
                if completed == 1 and gap_count > 0:
                    gap = 0
                    while gap < gap_count:
                        context_value = contexts[context_cursor]
                        context_cursor += 1
                        for address in addresses:
                            client.observe(context_value, address, 0, 0)
                            fixed_client.observe(context_value, address, 0, 0)
                        client.close(context_value)
                        fixed_client.close(context_value)
                        gap += 1
                context_value = contexts[context_cursor]
                context_cursor += 1
                for address in addresses:
                    client.observe(context_value, address, 0, 0)
                    client.observe(context_value, address, 1, 1)
                    fixed_client.observe(context_value, address, 0, 0)
                    fixed_client.observe(context_value, address, 1, 1)
                completed += 1
                transition = client.close(context_value)
                fixed_transition = fixed_client.close(context_value)
                if transition[0] == EV_STATE_BORN and first_birth == 0:
                    first_birth = completed
                if fixed_transition[0] == EV_STATE_BORN and fixed_birth == 0:
                    fixed_birth = completed
            exact += int(first_birth == expected)
            fixed_fail += int(fixed_birth != expected)
    return {"plates": plates, "exact": exact, "fixed_fail": fixed_fail}


def static_preflight() -> dict[str, Any]:
    if file_sha(CARD) != CARD_SHA:
        raise AssertionError("card hash")
    banned_names = {
        "dict",
        "set",
        "hash",
        "open",
        "sorted",
        "numpy",
        "torch",
        "tensorflow",
        "jax",
        "random",
        "secrets",
        "hmac",
    }
    ast_hits: list[str] = []
    for path in (CORE, WORKERS):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in banned_names:
                ast_hits.append(f"{path.name}:{node.lineno}:{node.func.id}")
            if isinstance(node, (ast.Dict, ast.Set, ast.SetComp, ast.DictComp)):
                ast_hits.append(f"{path.name}:{node.lineno}:{type(node).__name__}")
    if ast_hits:
        raise AssertionError(ast_hits)
    def exhaustive_width(pair_function) -> dict[str, int]:
        count_pairs = []
        n0 = 0
        while n0 <= 8:
            n1 = 0
            while n1 <= 8 - n0:
                if n0 + n1 > 0:
                    count_pairs.append((n0, n1))
                n1 += 1
            n0 += 1
        maximum_n = 1
        maximum_d = 1
        cases = 0

        def visit(remaining: int, start: int, numerator: int, denominator: int) -> None:
            nonlocal maximum_n, maximum_d, cases
            cases += 1
            maximum_n = max(maximum_n, numerator.bit_length())
            maximum_d = max(maximum_d, denominator.bit_length())
            index = start
            while index < len(count_pairs):
                c0, c1 = count_pairs[index]
                used = c0 + c1
                if used <= remaining:
                    pair_n, pair_d = pair_function(c0, c1)
                    visit(remaining - used, index, numerator * pair_n, denominator * pair_d)
                index += 1

        visit(8, 0, 1, 1)
        crossing_bound = 16 * (maximum_n + maximum_d) + 72 + 1
        return {
            "cases": cases,
            "context_n_bits": maximum_n,
            "context_d_bits": maximum_d,
            "crossing_bound_bits": crossing_bound,
        }

    kt_width = exhaustive_width(kt_pair)
    laplace_width = exhaustive_width(laplace_pair)
    if kt_width["crossing_bound_bits"] > WCROSS_BITS or laplace_width["crossing_bound_bits"] > WCROSS_BITS:
        raise AssertionError("crossing register proof")
    ratio6_n, ratio6_d = kt_pair(6, 0)
    single_n, single_d = kt_pair(1, 0)
    ratio6_num = ratio6_n * (single_d**6)
    ratio6_den = ratio6_d * (single_n**6)
    crossing = {
        "m6_two_lt": ratio6_num**2 < (1 << 9) * ratio6_den**2,
        "m6_three_gt": ratio6_num**3 > (1 << 9) * ratio6_den**3,
        "sign_probe": [sign_coupling_probe(-1), sign_coupling_probe(0), sign_coupling_probe(1)],
        "factorial16_bits": factorial_bounded(16).bit_length(),
        "kt_width": kt_width,
        "laplace_width": laplace_width,
    }
    if not all((crossing["m6_two_lt"], crossing["m6_three_gt"])):
        raise AssertionError("KT preflight")
    return {
        "card_sha": file_sha(CARD),
        "sources": source_hashes(),
        "ast_hits": ast_hits,
        "crossing": crossing,
        "rpersist_bits": 2288,
        "rexec_bits": 8408,
    }


def verify_source_seal() -> None:
    if not SEAL.exists():
        raise RuntimeError("source seal missing")
    expected: dict[str, str] = {}
    for line in SEAL.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[0] != "CARD":
            expected[parts[1]] = parts[0]
    actual = source_hashes()
    if expected != actual:
        raise RuntimeError(f"source seal mismatch expected={expected} actual={actual}")


def aggregate(worlds: list[dict[str, Any]]) -> dict[str, Any]:
    total: dict[str, int] = {}
    numeric = (
        "registrations",
        "future_docs",
        "path_equal",
        "early_future",
        "early_target",
        "initial_birth",
        "split_started",
        "split_closed",
        "split_stable",
        "binds",
        "direct_positive",
        "support",
        "actions",
        "opposite_difference",
        "target_u58_effect",
        "target_u58_action",
        "memory_full",
        "checkpoint_reload",
        "trit_early_merge",
        "trit_final_split",
        "aggregate_exact",
        "aggregate_abstain",
        "deranged_exact",
    )
    for key in numeric:
        total[key] = sum(int(world[key]) for world in worlds)
    total["worlds"] = len(worlds)
    return total


def verdict(totals: dict[str, int], crossing: dict[str, int], controls: dict[str, int]) -> tuple[str, list[str]]:
    worlds = int(totals["worlds"])
    gates = {
        "registrations": totals["registrations"] == 6 * worlds,
        "future_docs": totals["future_docs"] == 94 * worlds,
        "target_path": totals["path_equal"] == 94 * worlds,
        "early_future": totals["early_future"] == 16 * worlds,
        "early_target": totals["early_target"] == 68 * worlds,
        "initial_birth": totals["initial_birth"] == worlds,
        "split_started": totals["split_started"] == worlds,
        "split_closed": totals["split_closed"] == worlds,
        "split_stable": totals["split_stable"] == worlds,
        "binds": totals["binds"] == 2 * worlds,
        "direct_positive": totals["direct_positive"] == 8 * worlds,
        "support": totals["support"] == 24 * worlds,
        "actions": totals["actions"] == 48 * worlds,
        "opposite_difference": totals["opposite_difference"] == 24 * worlds,
        "target_u58_effect": totals["target_u58_effect"] == 24 * worlds,
        "target_u58_action": totals["target_u58_action"] == 24 * worlds,
        "memory_full": totals["memory_full"] == worlds,
        "reload": totals["checkpoint_reload"] == worlds,
        "crossing": crossing["exact"] == crossing["plates"],
        "fixed_support_fails": crossing["fixed_fail"] == (crossing["plates"] * 2 // 3),
        "laplace_initial": controls["laplace_initial"] == worlds,
        "laplace_no_final_split": controls["laplace_final_split"] == 0,
        "variant_exact": controls["variant_exact"] == controls["variant_total"],
        "aggregate_fails": controls["aggregate_exact"] == 0,
        "deranged_fails": controls["deranged_exact"] == 0,
        "aggregate_abstains": totals["aggregate_abstain"] == worlds,
        "trit_early_merge": totals["trit_early_merge"] == worlds,
        "trit_final_split": totals["trit_final_split"] == worlds,
    }
    failed = [name for name, passed in gates.items() if not passed]
    return ("GLIM3_214H_PASS" if not failed else "GLIM3_214H_FAIL"), failed


def run_experiment(mode: str, nonce_hex: Optional[str], output: Path) -> dict[str, Any]:
    if mode != "dev":
        verify_source_seal()
    if mode == "official" and nonce_hex is not None:
        raise ValueError("official mode forbids external nonce")
    nonce = bytes.fromhex(nonce_hex) if nonce_hex else secrets.token_bytes(32)
    if len(nonce) != 32:
        raise ValueError("nonce must be 32 bytes")
    commitment = hashlib.sha256(nonce).hexdigest()
    print("[NONCE-COMMIT]", commitment, flush=True)
    seeds = (99991,) if mode == "dev" else ((SACRIFICE_SEED,) if mode == "sacrifice" else OFFICIAL_SEEDS)
    partition_count = 1 if mode == "dev" else 10
    context = mp.get_context("spawn")
    estimators = (0, 0, 0, 0, 0, 1, 0, 0, 2)
    development_bank: Optional[UnifiedDevelopmentBank] = None
    future_bank: Optional[FutureBank] = None
    target_bank: Optional[TargetBank] = None
    if mode == "dev":
        development_bank = UnifiedDevelopmentBank(context, estimators, 5)
        future_clients = development_bank.future_clients
        target_clients = development_bank.target_clients
    else:
        future_bank = FutureBank(context, estimators)
        target_bank = TargetBank(context, 5)
        future_clients = future_bank.clients
        target_clients = target_bank.clients
    futures = future_clients[0:4]
    targets = target_clients[0:4]
    reload_future = future_clients[4]
    reload_target = target_clients[4]
    laplace = future_clients[5]
    variant = future_clients[6]
    crossing_client = future_clients[7]
    fixed_client = future_clients[8]
    started = time.time()
    world_results: list[dict[str, Any]] = []
    crossing_total = {"plates": 0, "exact": 0, "fixed_fail": 0}
    controls = {
        "laplace_initial": 0,
        "laplace_final_split": 0,
        "variant_exact": 0,
        "variant_total": 0,
        "aggregate_exact": 0,
        "deranged_exact": 0,
        "trit_early_merge": 0,
        "trit_final_split": 0,
    }
    try:
        world_number = 0
        for seed in seeds:
            for partition_index in range(partition_count):
                world = make_world(nonce, seed, world_number, partition_index)
                world["nonce_hex"] = nonce.hex()
                result = run_main_world(
                    nonce,
                    seed,
                    world_number,
                    partition_index,
                    futures,
                    targets,
                    reload_future,
                    reload_target,
                )
                world_results.append(result)
                laplace_result = run_laplace_world(world, laplace)
                controls["laplace_initial"] += laplace_result["initial"]
                controls["laplace_final_split"] += laplace_result["final_split"]
                reference_groups = result["groups"]
                for symbol_variant, complement, order_mode, state_reverse in (
                    (1, 0, 0, 0),
                    (0, 1, 0, 0),
                    (0, 0, 1, 0),
                    (0, 0, 2, 0),
                    (0, 0, 3, 0),
                    (0, 0, 0, 1),
                ):
                    groups = run_variant_future(
                        nonce,
                        seed,
                        world_number,
                        partition_index,
                        variant,
                        symbol_variant,
                        complement,
                        order_mode,
                        state_reverse,
                    )
                    controls["variant_total"] += 1
                    controls["variant_exact"] += int(groups == reference_groups)
                controls["trit_final_split"] += int(result["trit_final_split"])
                controls["trit_early_merge"] += int(result["trit_early_merge"])
                controls["aggregate_exact"] += int(result["aggregate_exact"])
                controls["deranged_exact"] += int(result["deranged_exact"])
                world_number += 1
            crossing = run_crossing_challenge(nonce, seed, crossing_client, fixed_client)
            for key in crossing_total:
                crossing_total[key] += int(crossing[key])
        totals = aggregate(world_results)
        decision, failed = verdict(totals, crossing_total, controls)
        result = {
            "experiment": "GLIM3_214H",
            "mode": mode,
            "card_sha256": file_sha(CARD),
            "source_sha256": source_hashes(),
            "nonce_commitment": commitment,
            "nonce_reveal": nonce.hex(),
            "seeds": list(seeds),
            "elapsed_seconds": time.time() - started,
            "totals": totals,
            "crossing": crossing_total,
            "controls": controls,
            "worlds": world_results,
            "verdict": decision,
            "failed": failed,
            "claim_boundary": "합성 예측상태 기전. 자연문 의미학습/BPC/자유생성 증분 0%p.",
        }
        output.write_text(stable_json(result), encoding="utf-8")
        result_sha = file_sha(output)
        output.with_suffix(output.suffix + ".sha256").write_text(
            f"{result_sha}  {output.name}\n", encoding="utf-8"
        )
        return result
    finally:
        if development_bank is not None:
            development_bank.stop()
        else:
            if future_bank is not None:
                future_bank.stop()
            if target_bank is not None:
                target_bank.stop()


def worker_smoke() -> dict[str, Any]:
    context = mp.get_context("spawn")
    future = FutureClient(context, 0)
    target = TargetClient(context, 700, 900)
    try:
        rows = []
        for address in range(100, 106):
            rows.append(future.register(address)[1])
        contexts = list(range(1000, 1007))
        events: list[int] = []
        for context_index, context_value in enumerate(contexts):
            for row, address in enumerate(range(100, 106)):
                z = (context_index & 1) if context_index < 3 else (0 if row < 3 else 1)
                future.observe(context_value, address, 0, z)
                answer = future.observe(context_value, address, 1, 1 ^ z)
                events.append(int(answer[4][0]))
            events.append(int(future.close(context_value)[0]))
        snapshot = future.snapshot()
        payload = future.export()
        future.load(payload)
        combined = combined_from_components(payload, target.export())
        return {
            "events": events,
            "state_count": sum(snapshot["state_live"]),
            "members": sorted(v for i, v in enumerate(snapshot["state_members"]) if snapshot["state_live"][i]),
            "future_bytes": len(payload),
            "target_bytes": len(target.export()),
            "combined_bytes": len(combined),
            "roundtrip": future.export() == payload,
        }
    finally:
        future.stop()
        target.stop()


def bank_smoke() -> dict[str, Any]:
    context = mp.get_context("spawn")
    future_bank = FutureBank(context, (0, 1, 2))
    try:
        future_sizes = []
        for lane, client in enumerate(future_bank.clients):
            client.reset()
            client.register(100 + lane)
            future_sizes.append(len(client.export()))
    finally:
        future_bank.stop()
    target_bank = TargetBank(context, 3)
    try:
        target_sizes = []
        for lane, client in enumerate(target_bank.clients):
            client.reset(200 + 2 * lane, 201 + 2 * lane)
            target_sizes.append(len(client.export()))
    finally:
        target_bank.stop()
    return {"future_sizes": future_sizes, "target_sizes": target_sizes}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("preflight", "smoke", "bank-smoke", "dev", "sacrifice", "official"), default="preflight")
    parser.add_argument("--nonce-hex", default=None)
    parser.add_argument("--output", default=str(BASE / "GLIM3_214H_results.json"))
    args = parser.parse_args()
    if args.mode == "preflight":
        print("[PREFLIGHT]", stable_json(static_preflight()))
        return
    if args.mode == "smoke":
        print("[SMOKE]", stable_json(worker_smoke()))
        return
    if args.mode == "bank-smoke":
        print("[BANK-SMOKE]", stable_json(bank_smoke()))
        return
    result = run_experiment(args.mode, args.nonce_hex, Path(args.output))
    print("[VERDICT]", result["verdict"], "failed=", result["failed"])
    print("[RESULT-SHA256]", file_sha(Path(args.output)))
    print("[RESULTS]", str(Path(args.output).resolve()))


if __name__ == "__main__":
    mp.freeze_support()
    main()
