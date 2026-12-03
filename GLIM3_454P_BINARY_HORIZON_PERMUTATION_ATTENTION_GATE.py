#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 454P: input-learned binary addresses permute native memory horizons."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_454P_이진주소_시간대순열주의_CARD.md"
OUTPUT = ROOT / "_glim3_454p_local" / "glim3_454p_results.json"
CODE_VERSION = "GLIM3_454P_BINARY_HORIZON_PERMUTATION_ATTENTION_GATE_V1"
ADDRESS_BITS = 2
HORIZONS = 4
BASE_LANES = G437.DIM // HORIZONS


class BinaryHorizonAddress(nn.Module):
    def __init__(self, core, dim: int) -> None:
        super().__init__()
        self.core = core
        self.dim = dim
        width = BASE_LANES * ADDRESS_BITS
        self.query_shadow = nn.Parameter(torch.empty(width, dim))
        self.key_shadow = nn.Parameter(torch.empty(width, dim))
        bound = 1.0 / math.sqrt(dim)
        nn.init.uniform_(self.query_shadow, -bound, bound)
        nn.init.uniform_(self.key_shadow, -bound, bound)

    def _project(self, states, shadow):
        projected = F.linear(
            self.core.fixed_word(states), self.core.hard_sign(shadow)
        ) / self.core.power_of_two_divisor(self.dim)
        bits = self.core.hard_sign(projected)
        return bits.view(states.size(0), states.size(1), BASE_LANES, ADDRESS_BITS)

    @staticmethod
    def one_hot(bits):
        positive = (bits + 1.0) * 0.5
        low, high = positive.unbind(dim=-1)
        return torch.stack(
            ((1-low)*(1-high), low*(1-high), (1-low)*high, low*high), dim=-1
        )

    def addresses(self, states, ownership_control: bool):
        key_source = torch.roll(states, shifts=1, dims=0) if ownership_control else states
        query_bits = self._project(states, self.query_shadow)
        key_bits = self._project(key_source, self.key_shadow)
        return query_bits, key_bits, self.one_hot(query_bits), self.one_hot(key_bits)


def route_blocks(blocks, one_hot, inverse: bool):
    result = torch.zeros_like(blocks)
    for offset in range(HORIZONS):
        shift = -offset if inverse else offset
        result = result + torch.roll(blocks, shifts=shift, dims=2) * one_hot[..., offset].unsqueeze(2)
    return result


def routed_native_memory(core, layer, current, key_hot, query_hot):
    write_mass = core.importance_word(layer.write_projection(current))
    values = layer.value_projection(current)
    mass_blocks = write_mass.view(*write_mass.shape[:-1], HORIZONS, BASE_LANES)
    weighted_blocks = (values * write_mass).view(
        *write_mass.shape[:-1], HORIZONS, BASE_LANES
    )
    routed_mass = route_blocks(mass_blocks, key_hot, inverse=False)
    routed_weighted = route_blocks(weighted_blocks, key_hot, inverse=False)
    phased_values = torch.empty_like(routed_weighted)
    phased_mass = torch.empty_like(routed_mass)
    for index in range(HORIZONS):
        rotation = core.HORIZON_ROTATION_STEPS[index]
        phased_values[..., index, :] = core._rotate_sequence_by_time(
            routed_weighted[..., index, :], rotation
        )
        phased_mass[..., index, :] = core._rotate_sequence_by_time(
            routed_mass[..., index, :], rotation
        )
    combined = torch.cat(
        (phased_values.reshape(*current.shape[:-1], -1),
         phased_mass.reshape(*current.shape[:-1], -1)), dim=-1
    )
    decay = torch.cat((layer.memory_decay, layer.memory_decay))
    scanned = core._dyadic_decay_scan(combined, decay)
    numerator, denominator = scanned.split(layer.dim, dim=-1)
    numerator = numerator.view(*current.shape[:-1], HORIZONS, BASE_LANES)
    denominator = denominator.view(*current.shape[:-1], HORIZONS, BASE_LANES)
    memories = torch.empty_like(numerator)
    for index in range(HORIZONS):
        normalized = core.fixed_word(
            numerator[..., index, :] / denominator[..., index, :].clamp_min(1)
        )
        memories[..., index, :] = core._rotate_sequence_by_time(
            normalized, core.HORIZON_ROTATION_STEPS[index], inverse=True
        )
    aligned = route_blocks(memories, query_hot, inverse=True)
    return aligned.reshape_as(current), {
        "mass_blocks": mass_blocks,
        "weighted_blocks": weighted_blocks,
        "routed_mass": routed_mass,
        "routed_weighted": routed_weighted,
    }


class HorizonRouteGLIM(G437.JointGLIM):
    def forward(
        self, token_ids, relation_enabled: bool,
        value_ownership_control: bool = False, return_internal: bool = False,
    ):
        identity = self.base.encode_ids(token_ids)
        first = self.base.context_layers[0](identity, context_mode="full")
        if relation_enabled:
            q_bits, k_bits, q_hot, k_hot = self.relation.addresses(
                first, value_ownership_control
            )
            memory, _ = routed_native_memory(
                self.core, self.base.context_layers[1], first, k_hot, q_hot
            )
            final, _ = self.base.context_layers[1]._apply_context(first, memory)
            q_nonzero = 1.0 - q_hot[..., 0].mean()
            k_nonzero = 1.0 - k_hot[..., 0].mean()
            diagnostics = {
                "relation": k_hot,
                "relation_word": memory,
                "gate": k_hot,
                "selected_fraction": k_nonzero,
                "query_nonzero_fraction": q_nonzero,
                "key_bucket_fractions": k_hot.mean(dim=(0,1,2)),
                "query_bucket_fractions": q_hot.mean(dim=(0,1,2)),
                "mid_state_change": k_nonzero,
                "finite": torch.isfinite(memory).all(),
            }
            middle = memory
        else:
            middle = first
            final = self.base.context_layers[1](first, context_mode="full")
            diagnostics = {
                "relation": None,
                "relation_word": torch.zeros_like(first),
                "gate": torch.zeros(1, device=first.device),
                "selected_fraction": torch.zeros((), device=first.device),
                "mid_state_change": torch.zeros((), device=first.device),
                "finite": torch.isfinite(first).all(),
            }
        logits = self.base.score_states(final)
        if return_internal:
            return logits, first, middle, final, diagnostics
        return logits


def route_signs(model):
    return {
        name: (getattr(model.relation, name).detach() >= 0).cpu()
        for name in ("query_shadow", "key_shadow")
    }


@torch.no_grad()
def route_exactness_audit(model, data, seq_len, device):
    x, _ = G437.pack(data["val_ids"], data["val_starts"][:2], seq_len, device)
    first = model.base.context_layers[0](model.base.encode_ids(x), context_mode="full")
    q_bits, k_bits, q_hot, k_hot = model.relation.addresses(first, False)
    memory, audit = routed_native_memory(
        model.core, model.base.context_layers[1], first, k_hot, q_hot
    )
    mass_before = audit["mass_blocks"].sum(dim=2)
    mass_after = audit["routed_mass"].sum(dim=2)
    value_before = audit["weighted_blocks"].sum(dim=2)
    value_after = audit["routed_weighted"].sum(dim=2)
    zero_hot = torch.zeros_like(k_hot)
    zero_hot[..., 0] = 1.0
    identity_memory, _ = routed_native_memory(
        model.core, model.base.context_layers[1], first, zero_hot, zero_hot
    )
    standard_memory, _, _ = model.base.context_layers[1]._memory_from_sequence(
        first, "full", False
    )
    return {
        "nonbinary_qk_values": int(sum(
            torch.count_nonzero((tensor != -1) & (tensor != 1)).item()
            for tensor in (q_bits, k_bits)
        )),
        "query_onehot_mismatches": int(torch.count_nonzero(q_hot.sum(-1) != 1)),
        "key_onehot_mismatches": int(torch.count_nonzero(k_hot.sum(-1) != 1)),
        "mass_permutation_mismatches": int(torch.count_nonzero(mass_before != mass_after)),
        "weighted_value_permutation_mismatches": int(torch.count_nonzero(value_before != value_after)),
        "zero_address_standard_memory_mismatches": int(torch.count_nonzero(identity_memory != standard_memory)),
        "query_nonzero_fraction": float(1.0 - q_hot[..., 0].mean()),
        "key_nonzero_fraction": float(1.0 - k_hot[..., 0].mean()),
        "query_bucket_fractions": [float(v) for v in q_hot.mean(dim=(0,1,2))],
        "key_bucket_fractions": [float(v) for v in k_hot.mean(dim=(0,1,2))],
        "nonfinite_values": int(torch.count_nonzero(~memory.isfinite())),
        "tested_addresses": int(q_bits.numel() + k_bits.numel()),
    }


def route_direct_gate(activation, xnor, training):
    checks = {
        "qk_binary": xnor["nonbinary_qk_values"] == 0,
        "query_onehot_exact": xnor["query_onehot_mismatches"] == 0,
        "key_onehot_exact": xnor["key_onehot_mismatches"] == 0,
        "mass_permutation_exact": xnor["mass_permutation_mismatches"] == 0,
        "weighted_value_permutation_exact": xnor["weighted_value_permutation_mismatches"] == 0,
        "zero_address_standard_exact": xnor["zero_address_standard_memory_mismatches"] == 0,
        "query_routes": xnor["query_nonzero_fraction"] >= 0.20,
        "key_routes": xnor["key_nonzero_fraction"] >= 0.20,
        "query_buckets_used": min(xnor["query_bucket_fractions"]) >= 0.05,
        "key_buckets_used": min(xnor["key_bucket_fractions"]) >= 0.05,
        "finite": xnor["nonfinite_values"] == 0,
        "ownership_changes_state": activation["main_control_final_q3_difference_fraction"] >= 0.05,
        "ownership_changes_argmax": activation["main_control_argmax_difference_fraction"] >= 0.05,
        "main_changes_argmax": activation["main_anchor_argmax_difference_fraction"] >= 0.05,
        "addresses_learn": training["main"]["relation_sign_flip_fraction"] > 0,
    }
    failures = [name for name, passed in checks.items() if not passed]
    return not failures, failures


def run(self_test: bool):
    originals = {
        "relation": G437.JointBinaryRelation,
        "model": G437.JointGLIM,
        "signs": G437.relation_signs,
        "xnor": G437.xnor_audit,
        "direct": G437.direct_gate,
        "card": G437.CARD,
        "output": G437.OUTPUT,
        "version": G437.CODE_VERSION,
    }
    try:
        G437.JointBinaryRelation = BinaryHorizonAddress
        G437.JointGLIM = HorizonRouteGLIM
        G437.relation_signs = route_signs
        G437.xnor_audit = route_exactness_audit
        G437.direct_gate = route_direct_gate
        G437.CARD = CARD
        G437.OUTPUT = OUTPUT
        G437.CODE_VERSION = CODE_VERSION
        result = G437.run(self_test)
    finally:
        G437.JointBinaryRelation = originals["relation"]
        G437.JointGLIM = originals["model"]
        G437.relation_signs = originals["signs"]
        G437.xnor_audit = originals["xnor"]
        G437.direct_gate = originals["direct"]
        G437.CARD = originals["card"]
        G437.OUTPUT = originals["output"]
        G437.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_437P_SELF_TEST_PASS": "GLIM3_454P_SELF_TEST_PASS",
        "GLIM3_437P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_454P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_437P_QUALITY_FAIL": "GLIM3_454P_QUALITY_FAIL",
        "GLIM3_437P_NO_SCORE_STOP": "GLIM3_454P_NO_SCORE_STOP",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "binary_query_key_address_bits_per_lane": ADDRESS_BITS,
            "base_lanes": BASE_LANES,
            "horizon_banks": HORIZONS,
            "all_native_writes_preserved_by_permutation": True,
            "native_ab_memory_preserved": True,
            "control": "same-coordinate_cross-document_key_address_roll",
            "human_semantic_labels": False,
            "external_models_weights_embeddings": False,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin dim64 binary horizon-address primary screen; no official "
            "58/66/38, packed-address speed, or quality claim before independent validation"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_454P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("이진주소 시간대순열주의 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
