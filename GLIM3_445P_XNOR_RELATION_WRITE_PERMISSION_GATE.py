#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 445P: binary XNOR permission on native GLIM A/B memory writes."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_445P_XNOR_관계쓰기허가_A_B기억_CARD.md"
OUTPUT = ROOT / "_glim3_445p_local" / "glim3_445p_results.json"
CODE_VERSION = "GLIM3_445P_XNOR_RELATION_WRITE_PERMISSION_GATE_V1"


class RelationWritePermission(nn.Module):
    def __init__(self, core, dim: int) -> None:
        super().__init__()
        self.core = core
        self.dim = dim
        self.query_shadow = nn.Parameter(torch.empty(dim, dim))
        self.key_shadow = nn.Parameter(torch.empty(dim, dim))
        self.value_shadow = nn.Parameter(torch.empty(dim, dim))
        bound = 1.0 / math.sqrt(dim)
        nn.init.uniform_(self.query_shadow, -bound, bound)
        nn.init.uniform_(self.key_shadow, -bound, bound)
        nn.init.uniform_(self.value_shadow, -bound, bound)

    def _project(self, states, shadow):
        projected = F.linear(
            self.core.fixed_word(states), self.core.hard_sign(shadow)
        ) / self.core.power_of_two_divisor(self.dim)
        return self.core.hard_sign(projected)

    def binary_qkv(self, states, value_ownership_control: bool):
        key_source = (
            torch.roll(states, shifts=1, dims=0)
            if value_ownership_control
            else states
        )
        query = self._project(states, self.query_shadow)
        key = self._project(key_source, self.key_shadow)
        value = self._project(states, self.value_shadow)
        return query, key, value

    def forward(self, states, value_ownership_control: bool):
        query, key, _ = self.binary_qkv(states, value_ownership_control)
        previous_key = torch.roll(key, shifts=1, dims=1)
        permission = (1.0 + query * previous_key) * 0.5
        permission = permission.clone()
        permission[:, 0, :] = 1.0
        return permission, {
            "relation": permission,
            "relation_word": permission,
            "gate": permission,
            "selected_fraction": permission[:, 1:, :].mean(),
            "mid_state_change": (permission[:, 1:, :] == 0).float().mean(),
            "finite": torch.isfinite(permission).all(),
        }


def gated_native_memory(core, layer, current, permission):
    write_mass = core.importance_word(layer.write_projection(current)) * permission
    values = layer.value_projection(current)
    weighted_values = values * write_mass
    phased_values = torch.empty_like(weighted_values)
    phased_mass = torch.empty_like(write_mass)
    for index, _ in enumerate(core.TIME_HORIZONS):
        start = index * layer.horizon_dim
        end = start + layer.horizon_dim
        rotation = core.HORIZON_ROTATION_STEPS[index]
        phased_values[..., start:end] = core._rotate_sequence_by_time(
            weighted_values[..., start:end], rotation
        )
        phased_mass[..., start:end] = core._rotate_sequence_by_time(
            write_mass[..., start:end], rotation
        )
    combined = torch.cat((phased_values, phased_mass), dim=-1)
    decay = torch.cat((layer.memory_decay, layer.memory_decay))
    state = core._dyadic_decay_scan(combined, decay)
    numerators, denominators = state.split(layer.dim, dim=-1)
    memories = []
    for index, _ in enumerate(core.TIME_HORIZONS):
        start = index * layer.horizon_dim
        end = start + layer.horizon_dim
        rotation = core.HORIZON_ROTATION_STEPS[index]
        normalized = core.fixed_word(
            numerators[..., start:end] / denominators[..., start:end].clamp_min(1)
        )
        memories.append(core._rotate_sequence_by_time(normalized, rotation, inverse=True))
    return torch.cat(memories, dim=-1).to(current.dtype)


class WritePermissionGLIM(G437.JointGLIM):
    def forward(
        self,
        token_ids,
        relation_enabled: bool,
        value_ownership_control: bool = False,
        return_internal: bool = False,
    ):
        identity = self.base.encode_ids(token_ids)
        first = self.base.context_layers[0](identity, context_mode="full")
        if relation_enabled:
            permission, diagnostics = self.relation(first, value_ownership_control)
            memory = gated_native_memory(
                self.core, self.base.context_layers[1], first, permission
            )
            final, _ = self.base.context_layers[1]._apply_context(first, memory)
            middle = memory
        else:
            middle = first
            final = self.base.context_layers[1](first, context_mode="full")
            diagnostics = {
                "relation": None,
                "relation_word": torch.zeros_like(first),
                "gate": torch.zeros_like(first),
                "selected_fraction": torch.zeros((), device=first.device),
                "mid_state_change": torch.zeros((), device=first.device),
                "finite": torch.isfinite(first).all(),
            }
        logits = self.base.score_states(final)
        if return_internal:
            return logits, first, middle, final, diagnostics
        return logits


@torch.no_grad()
def write_xnor_audit(model, data, seq_len, device):
    x, _ = G437.pack(data["val_ids"], data["val_starts"][:2], seq_len, device)
    first = model.base.context_layers[0](model.base.encode_ids(x), context_mode="full")
    query, key, _ = model.relation.binary_qkv(first, False)
    permission, diagnostics = model.relation(first, False)
    previous = torch.roll(key, shifts=1, dims=1)
    equality = (query == previous).to(permission.dtype)
    equality[:, 0, :] = 1.0
    return {
        "qk_xnor_permission_mismatches": int(torch.count_nonzero(permission != equality)),
        "nonbinary_qk_values": int(sum(
            torch.count_nonzero((tensor != -1) & (tensor != 1)).item()
            for tensor in (query, key)
        )),
        "nonbinary_permission_values": int(torch.count_nonzero((permission != 0) & (permission != 1))),
        "tested_permissions": int(permission.numel()),
        "permission_density": float(diagnostics["selected_fraction"]),
    }


def write_direct_gate(activation, xnor, training):
    density = xnor["permission_density"]
    checks = {
        "xnor_exact": xnor["qk_xnor_permission_mismatches"] == 0,
        "qk_binary": xnor["nonbinary_qk_values"] == 0,
        "permission_binary": xnor["nonbinary_permission_values"] == 0,
        "permission_not_saturated": 0.05 <= density <= 0.95,
        "writes_blocked": activation["mid_q3_state_change_fraction"] >= 0.05,
        "ownership_changes_state": activation["main_control_final_q3_difference_fraction"] >= 0.05,
        "ownership_changes_argmax": activation["main_control_argmax_difference_fraction"] >= 0.05,
        "main_changes_argmax": activation["main_anchor_argmax_difference_fraction"] >= 0.05,
        "qk_signs_learn": training["main"]["relation_sign_flip_fraction"] > 0,
    }
    failures = [name for name, passed in checks.items() if not passed]
    return not failures, failures


def run(self_test: bool):
    originals = {
        "relation": G437.JointBinaryRelation,
        "model": G437.JointGLIM,
        "xnor": G437.xnor_audit,
        "direct": G437.direct_gate,
        "card": G437.CARD,
        "output": G437.OUTPUT,
        "version": G437.CODE_VERSION,
    }
    try:
        G437.JointBinaryRelation = RelationWritePermission
        G437.JointGLIM = WritePermissionGLIM
        G437.xnor_audit = write_xnor_audit
        G437.direct_gate = write_direct_gate
        G437.CARD = CARD
        G437.OUTPUT = OUTPUT
        G437.CODE_VERSION = CODE_VERSION
        result = G437.run(self_test)
    finally:
        G437.JointBinaryRelation = originals["relation"]
        G437.JointGLIM = originals["model"]
        G437.xnor_audit = originals["xnor"]
        G437.direct_gate = originals["direct"]
        G437.CARD = originals["card"]
        G437.OUTPUT = originals["output"]
        G437.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_437P_SELF_TEST_PASS": "GLIM3_445P_SELF_TEST_PASS",
        "GLIM3_437P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_445P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_437P_QUALITY_FAIL": "GLIM3_445P_QUALITY_FAIL",
        "GLIM3_437P_NO_SCORE_STOP": "GLIM3_445P_NO_SCORE_STOP",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "separate_relation_memory": False,
            "native_ab_memory_preserved": True,
            "binary_xnor_write_permission": True,
            "permission_relation": "current_query_xnor_previous_key_per_channel",
        })
        result["activation"]["write_permission_fraction"] = result["activation"].pop("selected_one_fraction")
        result["activation"]["permission_nonzero_fraction"] = result["activation"].pop("nonzero_gate_channel_fraction")
        result["activation"]["blocked_write_fraction"] = result["activation"].pop("mid_q3_state_change_fraction")
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin dim64 binary-relation-native-write primary screen; no "
            "official 58/66/38 or quality-improvement claim before independent split"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_445P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("XNOR 관계쓰기허가 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
