#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 214H 공개 worker. 숨은 세계 생성·채점 코드는 이 모듈에 없다."""

from GLIM3_214H_PUBLIC_CORE import (
    FutureLearner,
    TargetStore,
    load_future_checkpoint_bytes,
    load_target_checkpoint_bytes,
)


OP_STOP = 0
OP_REGISTER = 1
OP_OBSERVE = 2
OP_CLOSE = 3
OP_QUERY = 4
OP_EXPORT = 5
OP_LOAD = 6
OP_SNAPSHOT = 7
OP_TARGET_OBSERVE = 8
OP_TARGET_DIRECT = 9
OP_TARGET_MIGRATE = 10
OP_TARGET_STATE = 11
OP_TARGET_ACTION = 12
OP_RESET = 13


def _u64(payload: bytes, offset: int) -> int:
    return int.from_bytes(payload[offset : offset + 8], "big")


def _transition_bytes(transition: tuple[int, ...]) -> bytes:
    event, sign, left, right, current_r, proposal_r, auxiliary = transition
    return b"".join(
        (
            int(event).to_bytes(1, "big"),
            int(sign).to_bytes(1, "big", signed=True),
            int(left).to_bytes(222, "big"),
            int(right).to_bytes(222, "big"),
            int(current_r).to_bytes(2, "big"),
            int(proposal_r).to_bytes(2, "big"),
            int(auxiliary & 0xFF).to_bytes(1, "big"),
        )
    )


def _future_request(learner, estimator: int, request: bytes):
        if not request:
            raise ValueError("empty request")
        opcode = request[0]
        if opcode == OP_RESET:
            if len(request) != 1:
                raise ValueError("RESET length")
            learner = FutureLearner(int(estimator))
            return learner, b"\x00"
        if opcode == OP_REGISTER:
            if len(request) != 9:
                raise ValueError("REGISTER length")
            event, row = learner.register_address(_u64(request, 1))
            return learner, int(event).to_bytes(1, "big") + int(row & 0xFF).to_bytes(1, "big")
        if opcode == OP_OBSERVE:
            if len(request) != 19:
                raise ValueError("OBSERVE length")
            answer = learner.observe(
                _u64(request, 1), _u64(request, 9), int(request[17]), int(request[18])
            )
            event, row, context_index, z, transition = answer
            prefix = b"".join(
                (
                    int(event).to_bytes(1, "big"),
                    int(row & 0xFF).to_bytes(1, "big"),
                    int(context_index & 0xFF).to_bytes(1, "big"),
                    int(z).to_bytes(1, "big"),
                )
            )
            return learner, prefix + _transition_bytes(transition)
        if opcode == OP_CLOSE:
            if len(request) != 9:
                raise ValueError("CLOSE length")
            transition = learner.close_context(_u64(request, 1))
            return learner, _transition_bytes(transition)
        if opcode == OP_QUERY:
            if len(request) != 17:
                raise ValueError("QUERY length")
            answer = learner.query_effect(_u64(request, 1), _u64(request, 9))
            return learner, bytes((255 if answer is None else int(answer),))
        if opcode == OP_EXPORT:
            if len(request) != 1:
                raise ValueError("EXPORT length")
            return learner, learner.future_checkpoint_bytes()
        if opcode == OP_LOAD:
            if len(request) != 229:
                raise ValueError("LOAD length")
            learner = load_future_checkpoint_bytes(request[1:], int(estimator))
            return learner, b"\x00"
        if opcode == OP_SNAPSHOT:
            if len(request) != 1:
                raise ValueError("SNAPSHOT length")
            payload = bytearray(32)
            index = 0
            while index < 8:
                payload[index] = int(learner.state_live[index])
                payload[8 + index] = int(learner.state_members[index])
                payload[16 + index] = int(learner.address_live[index])
                payload[24 + index] = int(learner.state_slot[index])
                index += 1
            return learner, bytes(payload)
        raise ValueError("future opcode")


def future_worker(connection, estimator: int = 0) -> None:
    learner = FutureLearner(int(estimator))
    while True:
        request = connection.recv_bytes()
        if request == bytes((OP_STOP,)):
            connection.send_bytes(b"\x00")
            return
        learner, response = _future_request(learner, int(estimator), request)
        connection.send_bytes(response)


def future_bank_worker(connection, estimators) -> None:
    learners = [FutureLearner(int(estimator)) for estimator in estimators]
    while True:
        request = connection.recv_bytes()
        if len(request) == 2 and request[0] == 255 and request[1] == OP_STOP:
            connection.send_bytes(b"\x00")
            return
        if len(request) < 2:
            raise ValueError("future bank request")
        lane = int(request[0])
        if lane < 0 or lane >= len(learners):
            raise ValueError("future bank lane")
        learner, response = _future_request(learners[lane], int(estimators[lane]), request[1:])
        learners[lane] = learner
        connection.send_bytes(response)


def _target_request(target, request: bytes):
        if not request:
            raise ValueError("empty target request")
        opcode = request[0]
        if opcode == OP_RESET:
            if len(request) != 17:
                raise ValueError("target RESET length")
            target = TargetStore(_u64(request, 1), _u64(request, 9))
            return target, b"\x00"
        if opcode == OP_TARGET_OBSERVE:
            if len(request) != 12:
                raise ValueError("target OBS length")
            event, context_index, z = target.observe(
                _u64(request, 1), int(request[9]), int(request[10]), int(request[11])
            )
            return target, bytes((int(event), int(context_index & 0xFF), int(z)))
        if opcode == OP_TARGET_DIRECT:
            if len(request) != 10:
                raise ValueError("target direct length")
            answer = target.query_address_effect(_u64(request, 1), int(request[9]))
            return target, bytes((255 if answer is None else int(answer),))
        if opcode == OP_TARGET_MIGRATE:
            if len(request) != 17:
                raise ValueError("target migrate length")
            live = [0] * 8
            members = [0] * 8
            index = 0
            while index < 8:
                live[index] = int(request[1 + index])
                members[index] = int(request[9 + index])
                index += 1
            event, count = target.migrate(live, members)
            return target, bytes((int(event), int(count)))
        if opcode == OP_TARGET_STATE:
            if len(request) != 10:
                raise ValueError("target state length")
            answer = target.query_state_effect(_u64(request, 1), int(request[9]))
            return target, bytes((255 if answer is None else int(answer),))
        if opcode == OP_TARGET_ACTION:
            if len(request) != 11:
                raise ValueError("target action length")
            answer = target.query_action(_u64(request, 1), int(request[9]), int(request[10]))
            if answer is None:
                return target, bytes((255,)) + (0).to_bytes(8, "big")
            else:
                return target, bytes((0,)) + int(answer).to_bytes(8, "big")
        if opcode == OP_EXPORT:
            if len(request) != 1:
                raise ValueError("target EXPORT length")
            return target, target.target_checkpoint_bytes()
        if opcode == OP_LOAD:
            if len(request) != 60:
                raise ValueError("target LOAD length")
            target = load_target_checkpoint_bytes(request[1:])
            return target, b"\x00"
        raise ValueError("target opcode")


def target_worker(connection, action0: int, action1: int) -> None:
    target = TargetStore(int(action0), int(action1))
    while True:
        request = connection.recv_bytes()
        if request == bytes((OP_STOP,)):
            connection.send_bytes(b"\x00")
            return
        target, response = _target_request(target, request)
        connection.send_bytes(response)


def target_bank_worker(connection, lane_count: int) -> None:
    targets = [TargetStore(2 * lane + 1, 2 * lane + 2) for lane in range(int(lane_count))]
    while True:
        request = connection.recv_bytes()
        if len(request) == 2 and request[0] == 255 and request[1] == OP_STOP:
            connection.send_bytes(b"\x00")
            return
        if len(request) < 2:
            raise ValueError("target bank request")
        lane = int(request[0])
        if lane < 0 or lane >= len(targets):
            raise ValueError("target bank lane")
        target, response = _target_request(targets[lane], request[1:])
        targets[lane] = target
        connection.send_bytes(response)


def combined_public_bank_worker(connection, estimators, target_lane_count: int) -> None:
    learners = [FutureLearner(int(estimator)) for estimator in estimators]
    targets = [TargetStore(2 * lane + 1, 2 * lane + 2) for lane in range(int(target_lane_count))]
    while True:
        request = connection.recv_bytes()
        if request == bytes((255, OP_STOP)):
            connection.send_bytes(b"\x00")
            return
        if len(request) < 3:
            raise ValueError("combined bank request")
        kind = int(request[0])
        lane = int(request[1])
        if kind == 0:
            if lane < 0 or lane >= len(learners):
                raise ValueError("combined future lane")
            learner, response = _future_request(learners[lane], int(estimators[lane]), request[2:])
            learners[lane] = learner
        elif kind == 1:
            if lane < 0 or lane >= len(targets):
                raise ValueError("combined target lane")
            target, response = _target_request(targets[lane], request[2:])
            targets[lane] = target
        else:
            raise ValueError("combined bank kind")
        connection.send_bytes(response)
