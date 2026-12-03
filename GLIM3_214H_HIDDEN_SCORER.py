#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 214H nonce 공개 뒤에만 작동하는 숨은채점기."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Sequence

from GLIM3_214H_HIDDEN_GENERATOR import (
    hidden_target_effect,
    make_hidden_world,
    public_world_schedule,
)
from GLIM3_214H_PUBLIC_PROTOCOL import (
    MSG_ERROR,
    MSG_HIDDEN_SCORE_REQUEST,
    MSG_HIDDEN_SCORE_RESULT,
    MSG_READY,
    decode_message,
    encode_message,
)


def _normalize_groups(groups: Sequence[Sequence[int]]) -> tuple[tuple[int, ...], ...]:
    normalized = tuple(sorted(tuple(sorted(int(value) for value in group)) for group in groups))
    flattened = [value for group in normalized for value in group]
    if len(flattened) != len(set(flattened)):
        raise ValueError("repeated physical address")
    return normalized


def _expected_groups(world: dict[str, Any]) -> tuple[tuple[int, ...], ...]:
    first = tuple(int(world["addresses"][index]) for index in tuple(world["left"]) + (6,))
    second = tuple(int(world["addresses"][index]) for index in tuple(world["right"]) + (7,))
    return _normalize_groups((first, second))


def _physical_maps(world: dict[str, Any]) -> tuple[dict[int, int], dict[int, int]]:
    addresses = {int(value): index for index, value in enumerate(world["addresses"])}
    contexts = {int(value): index for index, value in enumerate(world["target_contexts"])}
    return addresses, contexts


def _score_target_records(
    world: dict[str, Any], nonce: bytes, records: Iterable[dict[str, Any]]
) -> tuple[int, int]:
    address_map, context_map = _physical_maps(world)
    exact = 0
    total = 0
    for record in records:
        address = int(record["address"])
        context = int(record["context"])
        value = int(record["value"])
        if address not in address_map or context not in context_map or value not in (0, 1):
            raise ValueError("target record")
        expected = hidden_target_effect(
            world, nonce, address_map[address], context_map[context], lane=1
        )
        exact += int(value == expected)
        total += 1
    return exact, total


def score_revealed(
    nonce: bytes,
    commitment: str,
    public_request: dict[str, Any],
    worlds_per_seed: int = 10,
) -> dict[str, Any]:
    """약속값을 확인한 뒤 세계를 독립 재생성해 공개 채점과 맞댄다."""
    if len(nonce) != 32:
        raise ValueError("nonce length")
    observed_commitment = hashlib.sha256(nonce).hexdigest()
    if observed_commitment != str(commitment):
        raise ValueError("commitment mismatch")
    if str(public_request.get("commitment", "")) != str(commitment):
        raise ValueError("request commitment mismatch")

    schedule_exact = 0
    state_exact = 0
    oracle_group_exact = 0
    target_exact = 0
    target_total = 0
    oracle_target_exact = 0
    oracle_target_total = 0
    worlds = list(public_request.get("worlds", ()))
    for observed in worlds:
        seed = int(observed["seed"])
        world_number = int(observed["world"])
        variant = observed.get("variant", {})
        partition_index = world_number % int(worlds_per_seed)
        world = make_hidden_world(
            nonce,
            seed,
            world_number,
            partition_index,
            int(variant.get("symbol", 0)),
            int(variant.get("future_flip", 0)),
        )
        regenerated_public = public_world_schedule(world, nonce)
        schedule_exact += int(
            str(observed["schedule_sha256"]) == regenerated_public["schedule_sha256"]
        )
        expected_groups = _expected_groups(world)
        state_exact += int(_normalize_groups(observed["state_groups"]) == expected_groups)
        oracle_group_exact += int(_normalize_groups(observed["oracle_groups"]) == expected_groups)
        exact, total = _score_target_records(world, nonce, observed["target_effects"])
        target_exact += exact
        target_total += total
        exact, total = _score_target_records(world, nonce, observed["oracle_target_effects"])
        oracle_target_exact += exact
        oracle_target_total += total

    world_count = len(worlds)
    all_exact = int(
        world_count > 0
        and schedule_exact == world_count
        and state_exact == world_count
        and oracle_group_exact == world_count
        and target_total > 0
        and target_exact == target_total
        and oracle_target_total == target_total
        and oracle_target_exact == oracle_target_total
    )
    return {
        "commitment": observed_commitment,
        "nonce_reveal": nonce.hex(),
        "worlds": world_count,
        "schedule_exact": schedule_exact,
        "state_exact": state_exact,
        "oracle_group_exact": oracle_group_exact,
        "target_exact": target_exact,
        "target_total": target_total,
        "oracle_target_exact": oracle_target_exact,
        "oracle_target_total": oracle_target_total,
        "all_exact": all_exact,
        "verdict": "HIDDEN_PUBLIC_EXACT" if all_exact else "NO_SCORE",
    }


def hidden_scorer_worker(
    secret_reveal_recv: Any,
    request_recv: Any,
    result_send: Any,
    commitment: str,
    worlds_per_seed: int = 10,
) -> None:
    """공개 정답기 결과 요청을 먼저 받고, 비밀 Pipe의 reveal을 나중에 받는다."""
    result_send.send_bytes(encode_message(MSG_READY, {"role": "hidden_scorer"}))
    try:
        kind, request = decode_message(request_recv.recv_bytes())
        if kind != MSG_HIDDEN_SCORE_REQUEST:
            raise ValueError("hidden score request")
        nonce = secret_reveal_recv.recv_bytes()
        result = score_revealed(nonce, commitment, request, worlds_per_seed)
        # nonce_reveal은 reveal 후 채점기 출력이므로 공개-전 필터를 적용하지 않는다.
        result_send.send_bytes(encode_message(MSG_HIDDEN_SCORE_RESULT, result, public=False))
    except Exception as exc:
        result_send.send_bytes(
            encode_message(
                MSG_ERROR,
                {"role": "hidden_scorer", "error_type": type(exc).__name__},
            )
        )


def hidden_scorer_selftest() -> dict[str, Any]:
    secret = bytes(range(32))
    commitment = hashlib.sha256(secret).hexdigest()
    world = make_hidden_world(secret, 21480, 0, 0)
    schedule = public_world_schedule(world, secret)
    expected_groups = [list(group) for group in _expected_groups(world)]
    target_records: list[dict[str, int]] = []
    founders = (0, min(world["right"]))
    support_indices = [index for index in range(6) if index not in founders] + [6, 7]
    for address_index in support_indices:
        for target_index, context in enumerate(world["target_contexts"]):
            target_records.append(
                {
                    "address": int(world["addresses"][address_index]),
                    "context": int(context),
                    "value": hidden_target_effect(world, secret, address_index, target_index, 1),
                }
            )
    request = {
        "commitment": commitment,
        "worlds": [
            {
                "seed": 21480,
                "world": 0,
                "variant": {"symbol": 0, "future_flip": 0},
                "schedule_sha256": schedule["schedule_sha256"],
                "state_groups": expected_groups,
                "oracle_groups": expected_groups,
                "target_effects": target_records,
                "oracle_target_effects": target_records,
            }
        ],
    }
    result = score_revealed(secret, commitment, request)
    if not result["all_exact"]:
        raise AssertionError("hidden scorer selftest")
    return {
        "commitment": commitment,
        "worlds": result["worlds"],
        "all_exact": result["all_exact"],
    }


if __name__ == "__main__":
    print(json.dumps(hidden_scorer_selftest(), ensure_ascii=False, sort_keys=True))
