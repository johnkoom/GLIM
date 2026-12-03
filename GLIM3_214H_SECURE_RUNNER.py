#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 214H 격리 실행기.

이 파일은 숨은 세계 생성기와 숨은 채점기를 직접 불러오지 않는다.
생성기·채점기는 지연 불러오기 부트스트랩의 spawn 진입점으로만 시작하고,
공개 학습기는 PUBLIC_BOOTSTRAP 독립 프로세스의 길이접두 stdin/stdout만 쓴다.

DEV 판의 단일 질문:
    비밀 분할과 nonce가 공개 학습기 주소공간에 전혀 없는 상태에서도,
    공개 관측만으로 학습한 상태/목표 결과가 공개 정답기와 숨은 채점기에서
    동시에 exact인가?

DEV는 비공식 1세계 배관검사다. 알고리즘 승격이나 자연언어 성능을 주장하지
않으며, 공식 씨앗은 이 파일에서 실행하지 않는다.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Optional

from GLIM3_214H_HIDDEN_PROCESS_BOOTSTRAP import (
    generator_process_entry,
    hidden_bootstrap_selftest,
    scorer_process_entry,
)
from GLIM3_214H_PUBLIC_LOGGER import (
    logger_selftest,
    logger_worker,
    make_log_barrier,
    make_log_record,
)
from GLIM3_214H_PUBLIC_ORACLES import (
    evidence_oracle_worker,
    kt_compare_public,
    oracles_selftest,
)
from GLIM3_214H_PUBLIC_PROTOCOL import (
    CMD_REVEAL_TO_SCORER,
    CMD_START,
    CMD_STOP,
    MSG_COMMIT,
    MSG_ERROR,
    MSG_HIDDEN_SCORE_REQUEST,
    MSG_HIDDEN_SCORE_RESULT,
    MSG_LOG_ACK,
    MSG_PUBLIC_DONE,
    MSG_PUBLIC_WORLD,
    MSG_READY,
    MSG_ORACLE_REQUEST,
    MSG_ORACLE_RESULT,
    MSG_STOP,
    decode_message,
    encode_message,
    protocol_selftest,
    stable_json_bytes,
)
from GLIM3_214H_PUBLIC_WORKERS import (
    OP_CLOSE,
    OP_EXPORT,
    OP_OBSERVE,
    OP_REGISTER,
    OP_RESET,
    OP_STOP,
    OP_SNAPSHOT,
    OP_TARGET_MIGRATE,
    OP_TARGET_OBSERVE,
    OP_TARGET_STATE,
)


ROOT = Path(__file__).resolve().parent
PUBLIC_BOOTSTRAP = ROOT / "GLIM3_214H_PUBLIC_BOOTSTRAP.py"
RESULT_PATH = ROOT / "GLIM3_214H_SECURE_DEV_results.json"
LOG_PATH = ROOT / "GLIM3_214H_SECURE_DEV_events.ndjson"
DEV_SEED = 21479
DEV_NONCE = hashlib.sha256(b"GLIM3-214H-secure-runner-dev-only").digest()
PROCESS_TIMEOUT_SECONDS = 20.0


def _u64(value: int) -> bytes:
    converted = int(value)
    if not 0 <= converted < (1 << 64):
        raise ValueError("u64")
    return converted.to_bytes(8, "big")


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < int(size):
        piece = stream.read(int(size) - len(chunks))
        if not piece:
            raise EOFError("public worker closed")
        chunks.extend(piece)
    return bytes(chunks)


class PublicProcessClient:
    """공개 worker 하나와 동기 고정 프레임만 주고받는다."""

    __slots__ = ("role", "process", "closed")

    def __init__(self, role: str, *arguments: str) -> None:
        command = [
            sys.executable,
            "-u",
            str(PUBLIC_BOOTSTRAP),
            "--role",
            str(role),
            *[str(value) for value in arguments],
        ]
        self.role = str(role)
        self.process = subprocess.Popen(
            command,
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self.closed = False

    def request(self, payload: bytes) -> bytes:
        if self.closed or self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("public worker unavailable")
        body = bytes(payload)
        self.process.stdin.write(len(body).to_bytes(4, "big"))
        self.process.stdin.write(body)
        self.process.stdin.flush()
        try:
            size = int.from_bytes(_read_exact(self.process.stdout, 4), "big")
            if size <= 0 or size > 4 * 1024 * 1024:
                raise ValueError("public response frame")
            return _read_exact(self.process.stdout, size)
        except Exception as exc:
            detail = b""
            if self.process.stderr is not None and self.process.poll() is not None:
                detail = self.process.stderr.read()
            raise RuntimeError(
                f"public worker {self.role} failed: {detail.decode('utf-8', 'replace')}"
            ) from exc

    def close(self) -> None:
        if self.closed:
            return
        try:
            response = self.request(bytes((OP_STOP,)))
            if response != b"\x00":
                raise RuntimeError("public stop response")
        except Exception:
            if self.process.poll() is None:
                self.process.terminate()
        finally:
            self.closed = True
            if self.process.stdin is not None:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=PROCESS_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=PROCESS_TIMEOUT_SECONDS)
            if self.process.stdout is not None:
                self.process.stdout.close()
            if self.process.stderr is not None:
                self.process.stderr.close()


class OracleClient:
    __slots__ = ("role", "process", "request_send", "result_recv")

    def __init__(self, context: Any, role: str, target: Any) -> None:
        request_recv, request_send = context.Pipe(duplex=False)
        result_recv, result_send = context.Pipe(duplex=False)
        process = context.Process(target=target, args=(request_recv, result_send))
        process.start()
        request_recv.close()
        result_send.close()
        self.role = str(role)
        self.process = process
        self.request_send = request_send
        self.result_recv = result_recv
        kind, payload = _recv_protocol(result_recv, public=True)
        if kind != MSG_READY or payload.get("role") != self.role:
            raise RuntimeError(f"oracle {self.role} not ready")

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        self.request_send.send_bytes(encode_message(MSG_ORACLE_REQUEST, request))
        kind, payload = _recv_protocol(self.result_recv, public=True)
        if kind == MSG_ERROR:
            raise RuntimeError(f"oracle error: {payload}; request={request}")
        if kind != MSG_ORACLE_RESULT or payload.get("role") != self.role:
            raise RuntimeError("oracle response")
        return dict(payload["result"])

    def close(self) -> None:
        try:
            self.request_send.send_bytes(encode_message(MSG_STOP, {"role": self.role}))
        except (BrokenPipeError, EOFError, OSError):
            pass
        self.request_send.close()
        self.result_recv.close()
        self.process.join(timeout=PROCESS_TIMEOUT_SECONDS)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=PROCESS_TIMEOUT_SECONDS)
        if self.process.exitcode != 0:
            raise RuntimeError(f"oracle {self.role} exit {self.process.exitcode}")


def _recv_protocol(connection: Any, *, public: bool) -> tuple[int, Any]:
    if not connection.poll(PROCESS_TIMEOUT_SECONDS):
        raise TimeoutError("process message timeout")
    return decode_message(connection.recv_bytes(), public=public)


def _kt_oracle_safe_worker(request_recv: Any, result_send: Any) -> None:
    """기존 정답기의 left/right 키 충돌을 공개 안전 이름으로 바꾼다."""
    result_send.send_bytes(encode_message(MSG_READY, {"role": "public_kt_oracle"}))
    while True:
        kind, request = decode_message(request_recv.recv_bytes(), public=True)
        if kind == MSG_STOP:
            return
        if kind != MSG_ORACLE_REQUEST:
            result_send.send_bytes(
                encode_message(
                    MSG_ERROR,
                    {"role": "public_kt_oracle", "error_type": "BadMessage"},
                )
            )
            continue
        try:
            raw = kt_compare_public(
                request["evidence"],
                request["current_groups"],
                request["proposal_groups"],
            )
            safe = dict(raw)
            if "left" in safe:
                safe["cross_left"] = safe.pop("left")
            if "right" in safe:
                safe["cross_right"] = safe.pop("right")
            result_send.send_bytes(
                encode_message(
                    MSG_ORACLE_RESULT,
                    {"role": "public_kt_oracle", "result": safe},
                )
            )
        except Exception as exc:
            result_send.send_bytes(
                encode_message(
                    MSG_ERROR,
                    {
                        "role": "public_kt_oracle",
                        "error_type": type(exc).__name__,
                    },
                )
            )


def _snapshot_groups(
    snapshot: bytes, row_to_address: dict[int, int]
) -> tuple[list[list[int]], list[int], list[int], list[int]]:
    if len(snapshot) != 32:
        raise ValueError("snapshot length")
    live = [int(value) for value in snapshot[0:8]]
    members = [int(value) for value in snapshot[8:16]]
    address_live = [int(value) for value in snapshot[16:24]]
    state_slot = [int(value) for value in snapshot[24:32]]
    if sum(address_live) != 8 or set(row_to_address) != set(range(8)):
        raise AssertionError("eight public addresses required")
    groups: list[list[int]] = []
    for slot in range(8):
        if not live[slot]:
            continue
        physical = [
            int(row_to_address[row]) for row in range(8) if (members[slot] >> row) & 1
        ]
        if physical:
            groups.append(sorted(physical))
    groups.sort()
    return groups, live, members, state_slot


def _matrix_for_rows(
    evidence: dict[tuple[int, int], int], row_count: int, context_count: int
) -> list[list[int]]:
    return [
        [int(evidence.get((row, context), -1)) for context in range(context_count)]
        for row in range(row_count)
    ]


def _normalized_target_records(records: Iterable[dict[str, int]]) -> list[tuple[int, int, int]]:
    return sorted(
        (int(row["address"]), int(row["context"]), int(row["value"]))
        for row in records
    )


def _execute_public_world(
    schedule: dict[str, Any],
    kt_oracle: OracleClient,
    evidence_oracle: OracleClient,
    log_send: Any,
    log_sequence: int,
) -> tuple[dict[str, Any], int]:
    future = PublicProcessClient("future-single", "--estimator", "0")
    targets = {
        lane: PublicProcessClient(
            "target-single",
            "--action0",
            str(2 * lane + 1),
            "--action1",
            str(2 * lane + 2),
        )
        for lane in (1, 2, 3)
    }
    address_to_row: dict[int, int] = {}
    row_to_address: dict[int, int] = {}
    base_addresses: list[int] = []
    future_contexts: dict[int, int] = {}
    target_contexts: dict[int, int] = {}
    future_evidence: dict[tuple[int, int], int] = {}
    target_evidence: dict[tuple[int, int], int] = {}
    founders: set[int] = set()
    actions = [int(value) for value in schedule["actions"]]
    if len(actions) != 2 or actions[0] == actions[1]:
        raise ValueError("actions")
    try:
        for target in targets.values():
            response = target.request(bytes((OP_RESET,)) + _u64(actions[0]) + _u64(actions[1]))
            if response != b"\x00":
                raise AssertionError("target reset")

        for record in schedule["records"]:
            operation = str(record["op"])
            if operation == "register":
                address = int(record["address"])
                response = future.request(bytes((OP_REGISTER,)) + _u64(address))
                if len(response) != 2:
                    raise AssertionError("register response")
                row = int(response[1])
                address_to_row[address] = row
                row_to_address[row] = address
                base_addresses.append(address)
            elif operation == "future_observe":
                context_value = int(record["context"])
                address = int(record["address"])
                start = int(record["start"])
                end = int(record["end"])
                response = future.request(
                    bytes((OP_OBSERVE,))
                    + _u64(context_value)
                    + _u64(address)
                    + bytes((start, end))
                )
                if len(response) != 455:
                    raise AssertionError("future observe response")
                row = int(response[1])
                address_to_row[address] = row
                row_to_address[row] = address
                context_index = future_contexts.setdefault(context_value, len(future_contexts))
                effect = start ^ end
                old = future_evidence.get((row, context_index))
                if old is not None and old != effect:
                    raise AssertionError("future public conflict")
                future_evidence[(row, context_index)] = effect
            elif operation == "future_close":
                response = future.request(bytes((OP_CLOSE,)) + _u64(int(record["context"])))
                if len(response) != 451:
                    raise AssertionError("future close response")
            elif operation == "target_observe":
                lane = int(record["lane"])
                address = int(record["address"])
                if address not in address_to_row:
                    raise AssertionError("target address before register")
                context_value = int(record["context"])
                start = int(record["start"])
                end = int(record["end"])
                response = targets[lane].request(
                    bytes((OP_TARGET_OBSERVE,))
                    + _u64(context_value)
                    + bytes((address_to_row[address], start, end))
                )
                if len(response) != 3:
                    raise AssertionError("target observe response")
                context_index = target_contexts.setdefault(context_value, len(target_contexts))
                if lane == 1:
                    founders.add(address)
                    effect = start ^ end
                    key = (address_to_row[address], context_index)
                    old = target_evidence.get(key)
                    if old is not None and old != effect:
                        raise AssertionError("target public conflict")
                    target_evidence[key] = effect
            else:
                raise ValueError(f"unknown schedule operation {operation}")

        snapshot = future.request(bytes((OP_SNAPSHOT,)))
        state_groups, state_live, state_members, state_slot = _snapshot_groups(
            snapshot, row_to_address
        )
        if len(state_groups) != 2 or sorted(len(group) for group in state_groups) != [4, 4]:
            raise AssertionError("final public state must be 4+4")

        evidence = _matrix_for_rows(future_evidence, 8, len(future_contexts))
        base_rows = sorted(address_to_row[address] for address in base_addresses)
        kt_evidence = [[evidence[row][context] for context in range(3)] for row in base_rows]
        kt_result = kt_oracle.call(
            {
                "evidence": kt_evidence,
                "current_groups": [[row] for row in range(6)],
                "proposal_groups": [list(range(6))],
            }
        )
        target_matrix = _matrix_for_rows(target_evidence, 8, len(target_contexts))
        evidence_result = evidence_oracle.call(
            {"evidence": evidence, "target_evidence": target_matrix}
        )
        oracle_row_groups = [list(map(int, group)) for group in evidence_result["blocks"]]
        oracle_groups = sorted(
            sorted(int(row_to_address[row]) for row in group) for group in oracle_row_groups
        )

        for target in targets.values():
            response = target.request(
                bytes((OP_TARGET_MIGRATE,)) + bytes(state_live) + bytes(state_members)
            )
            if len(response) != 2 or int(response[1]) != 2:
                raise AssertionError("target migration")

        support_addresses = sorted(set(address_to_row) - founders)
        if len(support_addresses) != 6:
            raise AssertionError("support-0 address count")
        target_effects: list[dict[str, int]] = []
        for address in support_addresses:
            row = address_to_row[address]
            slot = state_slot[row]
            for context_value, context_index in sorted(
                target_contexts.items(), key=lambda pair: pair[1]
            ):
                response = targets[1].request(
                    bytes((OP_TARGET_STATE,)) + _u64(context_value) + bytes((slot,))
                )
                if response not in (b"\x00", b"\x01"):
                    raise AssertionError("target state abstained")
                target_effects.append(
                    {
                        "address": int(address),
                        "context": int(context_value),
                        "value": int(response[0]),
                    }
                )

        migrated = evidence_result.get("migrated_targets", [])
        if len(migrated) != len(oracle_row_groups):
            raise AssertionError("oracle target migration")
        support_set = set(support_addresses)
        oracle_target_effects: list[dict[str, int]] = []
        contexts_by_index = [
            context for context, _ in sorted(target_contexts.items(), key=lambda pair: pair[1])
        ]
        for block_index, rows in enumerate(oracle_row_groups):
            for row in rows:
                address = row_to_address[row]
                if address not in support_set:
                    continue
                for context_index, value in enumerate(migrated[block_index]):
                    if int(value) not in (0, 1):
                        raise AssertionError("oracle target abstained")
                    oracle_target_effects.append(
                        {
                            "address": int(address),
                            "context": int(contexts_by_index[context_index]),
                            "value": int(value),
                        }
                    )

        groups_match = int(state_groups == oracle_groups)
        targets_match = int(
            _normalized_target_records(target_effects)
            == _normalized_target_records(oracle_target_effects)
        )
        public_exact = int(
            int(kt_result["sign"]) == 1
            and not int(evidence_result.get("tie", 1))
            and groups_match
            and targets_match
            and len(target_effects) == 24
        )
        checkpoint = future.request(bytes((OP_EXPORT,)))
        if len(checkpoint) != 228:
            raise AssertionError("future checkpoint")
        result = {
            "seed": int(schedule["seed"]),
            "world": int(schedule["world"]),
            "variant": dict(schedule.get("variant", {})),
            "schedule_sha256": str(schedule["schedule_sha256"]),
            "state_groups": state_groups,
            "oracle_groups": oracle_groups,
            "target_effects": target_effects,
            "oracle_target_effects": oracle_target_effects,
            "public_kt_sign": int(kt_result["sign"]),
            "public_groups_match": groups_match,
            "public_targets_match": targets_match,
            "public_exact": public_exact,
            "future_checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest(),
        }
        log_sequence += 1
        log_send.send_bytes(
            make_log_record(
                0,
                log_sequence,
                OP_SNAPSHOT,
                snapshot.hex(),
                {
                    "world": int(schedule["world"]),
                    "schedule_sha256": str(schedule["schedule_sha256"]),
                    "public_exact": public_exact,
                },
            )
        )
        return result, log_sequence
    finally:
        for target in targets.values():
            target.close()
        future.close()


def _start_logger(context: Any, output_path: Path) -> tuple[Any, Any, Any]:
    log_recv, log_send = context.Pipe(duplex=False)
    ack_recv, ack_send = context.Pipe(duplex=False)
    process = context.Process(
        target=logger_worker,
        args=((log_recv,), str(output_path), ack_send),
    )
    process.start()
    log_recv.close()
    ack_send.close()
    return process, log_send, ack_recv


def _finish_logger(process: Any, log_send: Any, ack_recv: Any, barrier: int) -> None:
    log_send.send_bytes(make_log_barrier(int(barrier)))
    kind, payload = _recv_protocol(ack_recv, public=True)
    if kind != MSG_LOG_ACK or int(payload.get("barrier", -1)) != int(barrier):
        raise RuntimeError("logger fsync barrier")
    log_send.send_bytes(encode_message(MSG_STOP, {"reason": "public_scoring_complete"}))
    log_send.close()
    ack_recv.close()
    process.join(timeout=PROCESS_TIMEOUT_SECONDS)
    if process.is_alive():
        process.terminate()
        process.join(timeout=PROCESS_TIMEOUT_SECONDS)
    if process.exitcode != 0:
        raise RuntimeError(f"logger exit {process.exitcode}")


def run_secure_dev() -> dict[str, Any]:
    """고정 개발 nonce의 비공식 1세계로 격리 배관 전체를 검사한다."""
    context = mp.get_context("spawn")
    kt_oracle = OracleClient(context, "public_kt_oracle", _kt_oracle_safe_worker)
    evidence_oracle = OracleClient(
        context, "public_evidence_oracle", evidence_oracle_worker
    )
    logger_process, log_send, log_ack_recv = _start_logger(context, LOG_PATH)

    generator_public_recv, generator_public_send = context.Pipe(duplex=False)
    generator_control_recv, generator_control_send = context.Pipe(duplex=False)
    secret_recv, secret_send = context.Pipe(duplex=False)
    generator = context.Process(
        target=generator_process_entry,
        args=(
            generator_public_send,
            generator_control_recv,
            secret_send,
            "selftest",
            (DEV_SEED,),
            1,
            DEV_NONCE,
        ),
    )
    generator.start()
    generator_public_send.close()
    generator_control_recv.close()
    secret_send.close()

    scorer = None
    scorer_request_send = None
    scorer_result_recv = None
    worlds: list[dict[str, Any]] = []
    log_sequence = 0
    try:
        kind, ready = _recv_protocol(generator_public_recv, public=True)
        if kind != MSG_READY or ready.get("role") != "hidden_generator":
            raise RuntimeError("hidden generator not ready")
        kind, commit_payload = _recv_protocol(generator_public_recv, public=True)
        if kind != MSG_COMMIT:
            raise RuntimeError("commit must precede START")
        commitment = str(commit_payload["commitment"])
        print(f"[214H-COMMIT] {commitment}", flush=True)
        generator_control_send.send_bytes(bytes((CMD_START,)))

        while True:
            kind, payload = _recv_protocol(generator_public_recv, public=True)
            if kind == MSG_ERROR:
                raise RuntimeError(f"generator error {payload}")
            if kind == MSG_PUBLIC_DONE:
                if int(payload["worlds"]) != 1 or payload["commitment"] != commitment:
                    raise AssertionError("generator done")
                break
            if kind != MSG_PUBLIC_WORLD:
                raise RuntimeError("generator public message")
            observed, log_sequence = _execute_public_world(
                dict(payload), kt_oracle, evidence_oracle, log_send, log_sequence
            )
            worlds.append(observed)

        # 공개 정답기는 nonce 공개 전에 닫혀야 하고, 로그도 먼저 fsync한다.
        kt_oracle.close()
        evidence_oracle.close()
        _finish_logger(logger_process, log_send, log_ack_recv, barrier=1)
        if len(worlds) != 1 or not all(int(world["public_exact"]) for world in worlds):
            generator_control_send.send_bytes(bytes((CMD_STOP,)))
            raise AssertionError("public oracle exact failed; secret stays sealed")

        scorer_request_recv, scorer_request_send = context.Pipe(duplex=False)
        scorer_result_recv, scorer_result_send = context.Pipe(duplex=False)
        scorer = context.Process(
            target=scorer_process_entry,
            args=(secret_recv, scorer_request_recv, scorer_result_send, commitment, 1),
        )
        scorer.start()
        secret_recv.close()
        scorer_request_recv.close()
        scorer_result_send.close()
        kind, scorer_ready = _recv_protocol(scorer_result_recv, public=True)
        if kind != MSG_READY or scorer_ready.get("role") != "hidden_scorer":
            raise RuntimeError("hidden scorer not ready")
        score_request = {"commitment": commitment, "worlds": worlds}
        scorer_request_send.send_bytes(
            encode_message(MSG_HIDDEN_SCORE_REQUEST, score_request, public=True)
        )
        # 이 명령 뒤 nonce는 generator -> scorer 전용 Pipe로만 흐른다.
        generator_control_send.send_bytes(bytes((CMD_REVEAL_TO_SCORER,)))
        kind, hidden = _recv_protocol(scorer_result_recv, public=False)
        if kind == MSG_ERROR:
            hidden = {"verdict": "NO_SCORE", "error_type": hidden.get("error_type")}
        elif kind != MSG_HIDDEN_SCORE_RESULT:
            hidden = {"verdict": "NO_SCORE", "error_type": "BadHiddenMessage"}

        generator.join(timeout=PROCESS_TIMEOUT_SECONDS)
        scorer.join(timeout=PROCESS_TIMEOUT_SECONDS)
        hidden_exact = int(
            hidden.get("verdict") == "HIDDEN_PUBLIC_EXACT"
            and int(hidden.get("all_exact", 0)) == 1
            and str(hidden.get("commitment", "")) == commitment
            and generator.exitcode == 0
            and scorer.exitcode == 0
        )
        hidden_roles_in_runner = sorted(
            name
            for name in sys.modules
            if name.endswith("HIDDEN_GENERATOR") or name.endswith("HIDDEN_SCORER")
        )
        if hidden_roles_in_runner:
            hidden_exact = 0
        verdict = "GLIM3_214H_SECURE_DEV_PASS" if hidden_exact else "NO_SCORE"
        result = {
            "schema": "GLIM3_214H_SECURE_DEV_V1",
            "official": 0,
            "seed": DEV_SEED,
            "worlds": worlds,
            "commitment": commitment,
            "commit_before_start": 1,
            "public_oracles_before_reveal": 1,
            "logger_fsync_before_reveal": 1,
            "secret_path": "generator_to_scorer_only",
            "hidden_role_imports_in_runner": hidden_roles_in_runner,
            "process_exitcodes": {
                "generator": generator.exitcode,
                "scorer": scorer.exitcode,
            },
            "hidden": hidden,
            "verdict": verdict,
            "claim_boundary": (
                "비공식 1세계 격리 배관검사일 뿐이며 알고리즘 승격, "
                "자연언어 의미학습, 공식 씨앗 성능을 증명하지 않는다."
            ),
        }
        _write_json_fsync(RESULT_PATH, result)
        return result
    finally:
        for connection in (
            generator_public_recv,
            generator_control_send,
            scorer_request_send,
            scorer_result_recv,
        ):
            if connection is not None:
                try:
                    connection.close()
                except (AttributeError, OSError):
                    pass
        if scorer is not None and scorer.is_alive():
            scorer.terminate()
            scorer.join(timeout=PROCESS_TIMEOUT_SECONDS)
        if generator.is_alive():
            generator.terminate()
            generator.join(timeout=PROCESS_TIMEOUT_SECONDS)
        for oracle in (kt_oracle, evidence_oracle):
            if oracle.process.is_alive():
                try:
                    oracle.close()
                except Exception:
                    oracle.process.terminate()
                    oracle.process.join(timeout=PROCESS_TIMEOUT_SECONDS)
        if logger_process.is_alive():
            logger_process.terminate()
            logger_process.join(timeout=PROCESS_TIMEOUT_SECONDS)


def _write_json_fsync(path: Path, value: Any) -> None:
    body = stable_json_bytes(value) + b"\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(body)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def secure_runner_selftest() -> dict[str, Any]:
    source = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(Path(__file__)))
    forbidden_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [str(node.module or "")]
        else:
            continue
        for name in names:
            if name.endswith("HIDDEN_GENERATOR") or name.endswith("HIDDEN_SCORER"):
                forbidden_imports.append(name)
    if forbidden_imports:
        raise AssertionError(f"secure runner hidden imports: {forbidden_imports}")
    bootstrap_run = subprocess.run(
        [sys.executable, str(PUBLIC_BOOTSTRAP), "--selftest"],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=PROCESS_TIMEOUT_SECONDS,
    )
    public_bootstrap_result = json.loads(bootstrap_run.stdout)
    return {
        "secure_runner_hidden_imports": 0,
        "protocol": protocol_selftest(),
        "public_bootstrap": public_bootstrap_result,
        "hidden_bootstrap": hidden_bootstrap_selftest(),
        "public_oracles": oracles_selftest(),
        "public_logger": logger_selftest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("selftest", "dev"), default="selftest")
    args = parser.parse_args()
    if args.mode == "selftest":
        result = secure_runner_selftest()
    else:
        result = run_secure_dev()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
