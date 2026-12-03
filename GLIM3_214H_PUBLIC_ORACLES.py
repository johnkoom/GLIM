#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 214H 공개 KT 정답기와 공개 증거 정답기.

이 모듈은 nonce, 숨은 분할, 논리 주소를 import하지 않는다. 입력은
공개된 삼값 증거, 현재/제안 묶음, 목표 증인뿐이다.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Optional, Sequence

from GLIM3_214H_PUBLIC_PROTOCOL import (
    MSG_ERROR,
    MSG_ORACLE_REQUEST,
    MSG_ORACLE_RESULT,
    MSG_READY,
    MSG_STOP,
    decode_message,
    encode_message,
)


MAX_ROWS = 8
MAX_CONTEXTS = 16
STATE_BITS = 9


def _factorial(value: int) -> int:
    if not 0 <= int(value) <= 16:
        raise ValueError("factorial bound")
    answer = 1
    for factor in range(2, int(value) + 1):
        answer *= factor
    return answer


def _kt_pair(n0: int, n1: int) -> tuple[int, int]:
    total = int(n0) + int(n1)
    if n0 < 0 or n1 < 0 or total > MAX_ROWS:
        raise ValueError("KT count")
    numerator = _factorial(2 * int(n0)) * _factorial(2 * int(n1))
    denominator = (
        (1 << (2 * total))
        * _factorial(int(n0))
        * _factorial(int(n1))
        * _factorial(total)
    )
    return numerator, denominator


def _validate_evidence(evidence: Sequence[Sequence[int]]) -> list[list[int]]:
    if not 1 <= len(evidence) <= MAX_ROWS:
        raise ValueError("evidence rows")
    width = len(evidence[0])
    if not 1 <= width <= MAX_CONTEXTS:
        raise ValueError("evidence width")
    answer: list[list[int]] = []
    for row in evidence:
        if len(row) != width:
            raise ValueError("ragged evidence")
        converted = [int(value) for value in row]
        if any(value not in (-1, 0, 1) for value in converted):
            raise ValueError("trit")
        answer.append(converted)
    return answer


def _validate_groups(groups: Sequence[Sequence[int]], row_count: int) -> list[list[int]]:
    result: list[list[int]] = []
    seen: list[int] = []
    for group in groups:
        converted = sorted(int(row) for row in group)
        if not converted or len(set(converted)) != len(converted):
            raise ValueError("empty or repeated group")
        if converted[0] < 0 or converted[-1] >= int(row_count):
            raise ValueError("group row")
        result.append(converted)
        seen.extend(converted)
    if sorted(seen) != list(range(int(row_count))):
        raise ValueError("groups must cover rows exactly")
    result.sort()
    return result


def _model_nd(evidence: list[list[int]], groups: list[list[int]]) -> tuple[int, int, int]:
    numerator = 1
    denominator = 1
    width = len(evidence[0])
    for group in groups:
        for context_index in range(width):
            n0 = 0
            n1 = 0
            for row in group:
                value = evidence[row][context_index]
                n0 += int(value == 0)
                n1 += int(value == 1)
            pair_n, pair_d = _kt_pair(n0, n1)
            numerator *= pair_n
            denominator *= pair_d
    return numerator, denominator, STATE_BITS * len(groups)


def kt_compare_public(
    evidence: Sequence[Sequence[int]],
    current_groups: Sequence[Sequence[int]],
    proposal_groups: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """공개 삼값표만으로 KT 우도·상태비트 교차곱을 다시 계산한다."""
    rows = _validate_evidence(evidence)
    current = _validate_groups(current_groups, len(rows))
    proposal = _validate_groups(proposal_groups, len(rows))
    current_n, current_d, current_r = _model_nd(rows, current)
    proposal_n, proposal_d, proposal_r = _model_nd(rows, proposal)
    left = proposal_n * current_d * (1 << current_r)
    right = current_n * proposal_d * (1 << proposal_r)
    sign = 1 if left > right else (-1 if left < right else 0)
    return {
        "sign": sign,
        "cross_left": str(left),
        "cross_right": str(right),
        "current_bits": current_r,
        "proposal_bits": proposal_r,
        "cross_left_bits": left.bit_length(),
        "cross_right_bits": right.bit_length(),
    }


def _compatible(rows: list[list[int]], block: Sequence[int]) -> bool:
    width = len(rows[0])
    for context_index in range(width):
        value: Optional[int] = None
        for row in block:
            observed = rows[int(row)][context_index]
            if observed < 0:
                continue
            if value is not None and observed != value:
                return False
            value = observed
    return True


def minimal_compatible_blocks(evidence: Sequence[Sequence[int]]) -> dict[str, Any]:
    """숨은 분할 없이 삼값 증거를 충돌 없는 최소 블록으로 나눈다."""
    rows = _validate_evidence(evidence)
    count = len(rows)
    labels = [0] * count
    best_count = count + 1
    best: Optional[tuple[tuple[int, ...], ...]] = None
    tie = False

    def visit(index: int, maximum: int) -> None:
        nonlocal best_count, best, tie
        if index == count:
            block_count = maximum + 1
            if block_count > best_count:
                return
            blocks = [[] for _ in range(block_count)]
            for row, label in enumerate(labels):
                blocks[label].append(row)
            if not all(_compatible(rows, block) for block in blocks):
                return
            normalized = tuple(sorted(tuple(block) for block in blocks))
            if block_count < best_count:
                best_count = block_count
                best = normalized
                tie = False
            elif normalized != best:
                tie = True
            return
        for label in range(maximum + 2):
            labels[index] = label
            visit(index + 1, max(maximum, label))

    visit(1, 0)
    if best is None:
        raise AssertionError("no compatible blocks")
    return {"blocks": [list(block) for block in best], "tie": int(tie)}


def eligible_blocks(
    stable_evidence: Sequence[Sequence[int]],
    blocks: Sequence[Sequence[int]],
    new_evidence: Sequence[int],
) -> list[int]:
    rows = _validate_evidence(stable_evidence)
    checked_blocks = _validate_groups(blocks, len(rows))
    new_row = [int(value) for value in new_evidence]
    if len(new_row) != len(rows[0]) or any(value not in (-1, 0, 1) for value in new_row):
        raise ValueError("new evidence")
    answer: list[int] = []
    for block_index, block in enumerate(checked_blocks):
        overlap = 0
        valid = True
        for context_index, value in enumerate(new_row):
            if value < 0:
                continue
            state_value: Optional[int] = None
            for row in block:
                observed = rows[row][context_index]
                if observed < 0:
                    continue
                if state_value is not None and observed != state_value:
                    valid = False
                    break
                state_value = observed
            if not valid or state_value is None or state_value != value:
                valid = False
                break
            overlap += 1
        if valid and overlap > 0:
            answer.append(block_index)
    return answer


def migrate_public_targets(
    blocks: Sequence[Sequence[int]], target_evidence: Sequence[Sequence[int]]
) -> list[list[int]]:
    targets = _validate_evidence(target_evidence)
    checked_blocks = _validate_groups(blocks, len(targets))
    migrated: list[list[int]] = []
    width = len(targets[0])
    for block in checked_blocks:
        row_values: list[int] = []
        for context_index in range(width):
            value: Optional[int] = None
            conflict = False
            for row in block:
                observed = targets[row][context_index]
                if observed < 0:
                    continue
                if value is not None and value != observed:
                    conflict = True
                    break
                value = observed
            row_values.append(-2 if conflict else (-1 if value is None else value))
        migrated.append(row_values)
    return migrated


def evidence_oracle_public(request: dict[str, Any]) -> dict[str, Any]:
    evidence = request["evidence"]
    block_result = minimal_compatible_blocks(evidence)
    blocks = block_result["blocks"]
    result: dict[str, Any] = {
        "blocks": blocks,
        "tie": block_result["tie"],
    }
    if "new_evidence" in request:
        result["eligible"] = [
            eligible_blocks(evidence, blocks, row) for row in request["new_evidence"]
        ]
    if "target_evidence" in request:
        result["migrated_targets"] = migrate_public_targets(blocks, request["target_evidence"])
    return result


def _oracle_worker(request_recv: Any, result_send: Any, role: str) -> None:
    result_send.send_bytes(encode_message(MSG_READY, {"role": role}))
    while True:
        kind, request = decode_message(request_recv.recv_bytes())
        if kind == MSG_STOP:
            return
        if kind != MSG_ORACLE_REQUEST:
            result_send.send_bytes(
                encode_message(MSG_ERROR, {"role": role, "error_type": "BadMessage"})
            )
            continue
        try:
            if role == "public_kt_oracle":
                result = kt_compare_public(
                    request["evidence"], request["current_groups"], request["proposal_groups"]
                )
            else:
                result = evidence_oracle_public(request)
            result_send.send_bytes(
                encode_message(MSG_ORACLE_RESULT, {"role": role, "result": result})
            )
        except Exception as exc:
            result_send.send_bytes(
                encode_message(MSG_ERROR, {"role": role, "error_type": type(exc).__name__})
            )


def kt_oracle_worker(request_recv: Any, result_send: Any) -> None:
    _oracle_worker(request_recv, result_send, "public_kt_oracle")


def evidence_oracle_worker(request_recv: Any, result_send: Any) -> None:
    _oracle_worker(request_recv, result_send, "public_evidence_oracle")


def oracles_selftest() -> dict[str, Any]:
    shared = [0, 1, 0]
    split0 = [0, 1, 0, 1]
    split1 = [1, 0, 1, 0]
    evidence = [shared + split0 for _ in range(3)] + [shared + split1 for _ in range(3)]
    early = [shared for _ in range(6)]
    kt = kt_compare_public(early, [[0], [1], [2], [3], [4], [5]], [[0, 1, 2, 3, 4, 5]])
    partition = minimal_compatible_blocks(evidence)
    eligible = eligible_blocks(evidence, partition["blocks"], [0, -1, -1, 0, -1, -1, -1])
    targets = [[-1] * 4 for _ in range(6)]
    targets[0] = [0, 1, 0, 1]
    targets[3] = [1, 0, 1, 0]
    migrated = migrate_public_targets(partition["blocks"], targets)
    if kt["sign"] != 1 or len(partition["blocks"]) != 2 or partition["tie"] or len(eligible) != 1:
        raise AssertionError("public oracle selftest")
    return {
        "kt_positive": 1,
        "blocks": partition["blocks"],
        "eligible": eligible,
        "migrated_targets": migrated,
    }


if __name__ == "__main__":
    print(json.dumps(oracles_selftest(), ensure_ascii=False, sort_keys=True))
