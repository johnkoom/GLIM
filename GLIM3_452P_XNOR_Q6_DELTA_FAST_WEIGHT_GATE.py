#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 452P: binary Q/K/V with an error-correcting Q6 fast-weight memory."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_439P_XNOR_LEARNED_ADDRESS_LEDGER_GATE as G439


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_452P_XNOR_Q6_델타고속기억_CARD.md"
OUTPUT = ROOT / "_glim3_452p_local" / "glim3_452p_results.json"
CODE_VERSION = "GLIM3_452P_XNOR_Q6_DELTA_FAST_WEIGHT_GATE_V1"
KEY_BITS = 8
VALUE_BITS = 16
Q6_SCALE = 64
Q6_MIN = -32.0
Q6_MAX = 31.984375
Q6_MIN_INT = -2048
Q6_MAX_INT = 2047


def q6_ste(value: torch.Tensor) -> torch.Tensor:
    """RNE Q6 forward with a straight-through training surrogate."""
    hard = torch.round(value * Q6_SCALE).clamp(Q6_MIN_INT, Q6_MAX_INT) / Q6_SCALE
    return value + (hard - value).detach()


class DeltaFastWeightMemory(nn.Module):
    def __init__(self, core, dim: int) -> None:
        super().__init__()
        self.core = core
        self.dim = dim
        self.query_shadow = nn.Parameter(torch.empty(G437.HEADS * KEY_BITS, dim))
        self.key_shadow = nn.Parameter(torch.empty(G437.HEADS * KEY_BITS, dim))
        self.value_shadow = nn.Parameter(torch.empty(G437.HEADS * VALUE_BITS, dim))
        bound = 1.0 / math.sqrt(dim)
        nn.init.uniform_(self.query_shadow, -bound, bound)
        nn.init.uniform_(self.key_shadow, -bound, bound)
        nn.init.uniform_(self.value_shadow, -bound, bound)

    def _project(self, states: torch.Tensor, shadow: torch.Tensor, width: int):
        projected = F.linear(
            self.core.fixed_word(states), self.core.hard_sign(shadow)
        ) / self.core.power_of_two_divisor(self.dim)
        binary = self.core.hard_sign(projected)
        shape = (states.size(0), states.size(1), G437.HEADS, width)
        return binary.view(shape).transpose(1, 2)

    def binary_qkv(self, states: torch.Tensor, additive_control: bool):
        del additive_control
        return (
            self._project(states, self.query_shadow, KEY_BITS),
            self._project(states, self.key_shadow, KEY_BITS),
            self._project(states, self.value_shadow, VALUE_BITS),
        )

    def recurrent_read(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        delta_mode: bool,
        keep_trajectory: bool = False,
    ):
        batch, heads, length, _ = query.shape
        state = query.new_zeros(batch, heads, VALUE_BITS, KEY_BITS)
        reads = []
        states = []
        active_count = improve_count = event_count = 0
        saturated_count = state_count = 0
        for position in range(length):
            k_t = key[:, :, position, :]
            q_t = query[:, :, position, :]
            v_t = value[:, :, position, :]
            prediction = torch.einsum("bhvk,bhk->bhv", state, k_t)
            error = v_t - prediction
            write_value = error if delta_mode else v_t
            write_value = q6_ste(write_value / KEY_BITS)
            state = q6_ste(
                state + write_value.unsqueeze(-1) * k_t.unsqueeze(-2)
            )
            read = torch.einsum("bhvk,bhk->bhv", state, q_t)
            reads.append(read)
            if keep_trajectory:
                states.append(state)
            with torch.no_grad():
                post_prediction = torch.einsum(
                    "bhvk,bhk->bhv", state.detach(), k_t.detach()
                )
                before = error.detach().abs().sum(dim=-1)
                after = (v_t.detach() - post_prediction).abs().sum(dim=-1)
                active_count += int(torch.count_nonzero(before > 0))
                improve_count += int(torch.count_nonzero(after < before))
                event_count += int(before.numel())
                saturated_count += int(torch.count_nonzero(
                    (state.detach() <= Q6_MIN) | (state.detach() >= Q6_MAX)
                ))
                state_count += int(state.numel())
        read_tensor = torch.stack(reads, dim=2)
        trajectory = torch.stack(states, dim=2) if keep_trajectory else None
        statistics = {
            "update_active_fraction": active_count / max(event_count, 1),
            "residual_improvement_fraction": improve_count / max(active_count, 1),
            "q6_saturation_fraction": saturated_count / max(state_count, 1),
        }
        return read_tensor, trajectory, statistics

    def forward(self, states: torch.Tensor, additive_control: bool):
        query, key, value = self.binary_qkv(states, additive_control)
        raw, _, statistics = self.recurrent_read(
            query, key, value, delta_mode=not additive_control
        )
        compact = raw.transpose(1, 2).reshape(states.size(0), states.size(1), -1)
        memory = self.core.fixed_word(compact.repeat_interleave(2, dim=-1))
        return memory, {
            "relation": None,
            "relation_word": memory,
            "gate": (memory != 0).to(memory.dtype),
            "selected_fraction": memory.new_tensor(statistics["update_active_fraction"]),
            "relation_density": memory.new_ones(()),
            "mid_state_change": (memory != states).float().mean(),
            "finite": torch.isfinite(memory).all() & torch.isfinite(raw).all(),
            **{name: memory.new_tensor(value) for name, value in statistics.items()},
        }


def rne_divide_eight(values: np.ndarray) -> np.ndarray:
    absolute = np.abs(values)
    quotient = absolute // KEY_BITS
    remainder = absolute % KEY_BITS
    increment = (remainder > KEY_BITS // 2) | (
        (remainder == KEY_BITS // 2) & ((quotient & 1) == 1)
    )
    rounded = quotient + increment.astype(np.int64)
    return np.where(values < 0, -rounded, rounded)


def independent_integer_delta(
    query: np.ndarray, key: np.ndarray, value: np.ndarray
):
    batch, heads, length, _ = query.shape
    state = np.zeros((batch, heads, VALUE_BITS, KEY_BITS), dtype=np.int64)
    reads = []
    states = []
    for position in range(length):
        k_t = key[:, :, position, :]
        q_t = query[:, :, position, :]
        v_t = value[:, :, position, :]
        prediction = np.einsum("bhvk,bhk->bhv", state, k_t)
        error = Q6_SCALE * v_t - prediction
        write_value = rne_divide_eight(error)
        state = np.clip(
            state + write_value[..., None] * k_t[..., None, :],
            Q6_MIN_INT,
            Q6_MAX_INT,
        )
        reads.append(np.einsum("bhvk,bhk->bhv", state, q_t))
        states.append(state.copy())
    return np.stack(reads, axis=2), np.stack(states, axis=2)


@torch.no_grad()
def delta_exactness_audit(model, data, seq_len, device):
    x, _ = G437.pack(data["val_ids"], data["val_starts"][:2], seq_len, device)
    identity = model.base.encode_ids(x)
    first = model.base.context_layers[0](identity, context_mode="full")
    query, key, value = model.relation.binary_qkv(first, False)
    dot = torch.matmul(query, key.transpose(-2, -1)).round().to(torch.int64)
    matches = (query.unsqueeze(-2) == key.unsqueeze(-3)).sum(-1).to(torch.int64)
    rebuilt = 2 * matches - KEY_BITS
    read, trajectory, statistics = model.relation.recurrent_read(
        query, key, value, delta_mode=True, keep_trajectory=True
    )
    q_np = query.to(torch.int64).cpu().numpy()
    k_np = key.to(torch.int64).cpu().numpy()
    v_np = value.to(torch.int64).cpu().numpy()
    expected_read, expected_states = independent_integer_delta(q_np, k_np, v_np)
    actual_read = torch.round(read * Q6_SCALE).to(torch.int64).cpu().numpy()
    actual_states = torch.round(trajectory * Q6_SCALE).to(torch.int64).cpu().numpy()
    return {
        "qk_dot_xnor_mismatches": int(torch.count_nonzero(dot != rebuilt)),
        "q6_read_integer_mismatches": int(np.count_nonzero(actual_read != expected_read)),
        "q6_state_integer_mismatches": int(np.count_nonzero(actual_states != expected_states)),
        "nonbinary_qkv_values": int(sum(
            torch.count_nonzero((tensor != -1) & (tensor != 1)).item()
            for tensor in (query, key, value)
        )),
        "tested_scores": int(dot.numel()),
        "tested_q6_states": int(actual_states.size),
        **statistics,
    }


def delta_direct_gate(activation, xnor, training):
    checks = {
        "xnor_exact": xnor["qk_dot_xnor_mismatches"] == 0,
        "q6_read_integer_exact": xnor["q6_read_integer_mismatches"] == 0,
        "q6_state_integer_exact": xnor["q6_state_integer_mismatches"] == 0,
        "qkv_binary": xnor["nonbinary_qkv_values"] == 0,
        "delta_updates_active": xnor["update_active_fraction"] >= 0.20,
        "delta_reduces_residual": xnor["residual_improvement_fraction"] >= 0.20,
        "q6_not_saturated": xnor["q6_saturation_fraction"] < 0.01,
        "memory_nonzero": activation["nonzero_gate_channel_fraction"] >= 0.05,
        "delta_changes_state": activation["main_control_final_q3_difference_fraction"] >= 0.05,
        "delta_changes_argmax": activation["main_control_argmax_difference_fraction"] >= 0.05,
        "main_changes_argmax": activation["main_anchor_argmax_difference_fraction"] >= 0.05,
        "relation_signs_learn": training["main"]["relation_sign_flip_fraction"] > 0,
    }
    failures = [name for name, passed in checks.items() if not passed]
    return not failures, failures


def run(self_test: bool):
    originals = {
        "relation": G439.LearnedAddressLedger,
        "xnor": G439.ledger_xnor_audit,
        "direct": G439.ledger_direct_gate,
        "card": G439.CARD,
        "output": G439.OUTPUT,
        "version": G439.CODE_VERSION,
    }
    try:
        G439.LearnedAddressLedger = DeltaFastWeightMemory
        G439.ledger_xnor_audit = delta_exactness_audit
        G439.ledger_direct_gate = delta_direct_gate
        G439.CARD = CARD
        G439.OUTPUT = OUTPUT
        G439.CODE_VERSION = CODE_VERSION
        result = G439.run(self_test)
    finally:
        G439.LearnedAddressLedger = originals["relation"]
        G439.ledger_xnor_audit = originals["xnor"]
        G439.ledger_direct_gate = originals["direct"]
        G439.CARD = originals["card"]
        G439.OUTPUT = originals["output"]
        G439.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_439P_SELF_TEST_PASS": "GLIM3_452P_SELF_TEST_PASS",
        "GLIM3_439P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_452P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_439P_QUALITY_FAIL": "GLIM3_452P_QUALITY_FAIL",
        "GLIM3_439P_NO_SCORE_STOP": "GLIM3_452P_NO_SCORE_STOP",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        config = result["configuration"]
        for name in (
            "address_bits_per_head", "address_buckets_per_head",
            "all_exact_address_matches_accumulated", "integer_value_ledger",
        ):
            config.pop(name, None)
        config.update({
            "key_query_bits_per_head": KEY_BITS,
            "value_bits_per_head": VALUE_BITS,
            "qkv_binary_pm1": True,
            "fast_weight_state": "signed_q6_rne_saturating",
            "delta_divisor": KEY_BITS,
            "main_update": "error_correcting_delta",
            "control_update": "additive_same_qkv",
            "current_input_write_before_read": True,
            "human_semantic_labels": False,
            "external_models_weights_embeddings": False,
        })
        activation = result["activation"]
        activation["delta_update_nonzero_fraction"] = activation.pop("nonempty_read_fraction")
        activation["delta_memory_nonzero_fraction"] = activation.pop("ledger_nonzero_fraction")
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin dim64 primary screen of binary-QKV/Q6 delta memory; "
            "no official 58/66/38, packed-XNOR speed, or quality claim before independent validation"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_452P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("델타 고속기억 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
