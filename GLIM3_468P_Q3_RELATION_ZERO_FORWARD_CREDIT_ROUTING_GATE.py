#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 468P: zero-forward Q3 relation reroutes only backward credit."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE as G460


_ORIGINAL_Q3_BITSLICE_AUDIT = G460.q3_bitslice_audit


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_468P_Q3관계_영앞방향_신용치환_CARD.md"
OUTPUT = ROOT / "_glim3_468p_local" / "glim3_468p_results.json"
CODE_VERSION = "GLIM3_468P_Q3_RELATION_ZERO_FORWARD_CREDIT_ROUTING_GATE_V1"


class Q3ZeroForwardCreditRoutingGLIM(G437.JointGLIM):
    def _route(self, first, ownership_control):
        query, key, _ = self.relation.q3_qkv(first, False)
        length = first.size(1)
        score = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(G437.HEAD_DIM)
        allowed = torch.tril(
            torch.ones(length, length, dtype=torch.bool, device=first.device), diagonal=-1
        )
        masked = score.masked_fill(~allowed.view(1, 1, length, length), -1e4)
        relation = torch.softmax(masked.float(), dim=-1).to(score.dtype)
        has_past = (torch.arange(length, device=first.device) > 0).to(score.dtype)
        relation = relation * has_past.view(1, 1, length, 1)
        source = torch.roll(first, shifts=1, dims=0) if ownership_control else first
        routed = torch.matmul(relation.mean(1), source)
        routed = routed.clone()
        routed[:, 0] = first[:, 0]
        ghost = first.detach() + (routed - routed.detach())
        return ghost, routed, relation, query, key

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
            middle, routed, relation, _, _ = self._route(
                first, value_ownership_control
            )
            selected = relation[:, :, 1:].sum(-1).mean() if first.size(1) > 1 else relation.sum() * 0
            diagnostics = {
                "relation": relation,
                "relation_word": routed,
                "gate": torch.ones(G437.DIM, device=first.device),
                "selected_fraction": selected,
                "mid_state_change": (middle != first).float().mean(),
                "finite": torch.isfinite(middle).all() & torch.isfinite(relation).all(),
            }
        else:
            middle = first
            diagnostics = {
                "relation": None,
                "relation_word": torch.zeros_like(first),
                "gate": torch.zeros(G437.DIM, device=first.device),
                "selected_fraction": torch.zeros((), device=first.device),
                "mid_state_change": torch.zeros((), device=first.device),
                "finite": torch.isfinite(first).all(),
            }
        final = self.base.context_layers[1](middle, context_mode="full")
        logits = self.base.score_states(final)
        if return_internal:
            return logits, first, middle, final, diagnostics
        return logits


def _gradient_snapshot(model, x, y, enabled, control):
    model.zero_grad(set_to_none=True)
    logits, first, middle, final, diagnostics = model(
        x, enabled, control, True
    )
    first.retain_grad()
    loss = F.cross_entropy(
        logits[..., 1:].reshape(-1, logits.size(-1) - 1),
        y.reshape(-1) - 1,
        label_smoothing=0.10,
    )
    loss.backward()
    downstream = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None and (
            name.startswith("base.context_layers.1.")
            or name.startswith("base.output_register.")
        )
    }
    qk_norm = 0.0
    for name in ("query_shadow", "key_shadow"):
        gradient = getattr(model.relation, name).grad
        if gradient is not None:
            qk_norm += float(gradient.detach().norm())
    return {
        "logits": logits.detach(),
        "first_gradient": first.grad.detach().clone(),
        "middle": middle.detach(),
        "final": final.detach(),
        "loss": loss.detach(),
        "downstream": downstream,
        "qk_gradient_norm": qk_norm,
        "relation": None if diagnostics["relation"] is None else diagnostics["relation"].detach(),
    }


def ghost_route_audit(model, data, seq_len, device):
    result = _ORIGINAL_Q3_BITSLICE_AUDIT(model, data, seq_len, device)
    x, y = G437.pack(data["val_ids"], data["val_starts"][:2], seq_len, device)
    model.train()
    main = _gradient_snapshot(model, x, y, True, False)
    control = _gradient_snapshot(model, x, y, True, True)
    anchor = _gradient_snapshot(model, x, y, False, False)
    downstream_names = sorted(set(main["downstream"]) | set(anchor["downstream"]))
    downstream_error = 0.0
    for name in downstream_names:
        left = main["downstream"].get(name)
        right = anchor["downstream"].get(name)
        if left is None or right is None:
            downstream_error = float("inf")
            break
        downstream_error = max(downstream_error, float((left - right).abs().max()))
    relation = main["relation"]
    row_error = float((relation[:, :, 1:].sum(-1) - 1.0).abs().max())
    result.update({
        "zero_forward_middle_mismatches": int(torch.count_nonzero(main["middle"] != anchor["middle"])),
        "zero_forward_final_mismatches": int(torch.count_nonzero(main["final"] != anchor["final"])),
        "zero_forward_logit_mismatches": int(torch.count_nonzero(main["logits"] != anchor["logits"])),
        "zero_forward_loss_absolute_error": float((main["loss"] - anchor["loss"]).abs()),
        "downstream_gradient_max_error": downstream_error,
        "credit_mass_max_error": row_error,
        "upstream_main_anchor_gradient_difference_fraction": float((main["first_gradient"] != anchor["first_gradient"]).float().mean()),
        "upstream_main_control_gradient_difference_fraction": float((main["first_gradient"] != control["first_gradient"]).float().mean()),
        "qk_gradient_norm": main["qk_gradient_norm"],
        "qk_gradient_finite": math.isfinite(main["qk_gradient_norm"]),
    })
    model.zero_grad(set_to_none=True)
    return result


def ghost_direct_gate(activation, xnor, training):
    checks = {
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "qkv_q3_exact": xnor["qkv_q3_mismatches"] == 0,
        "causal_exact": xnor["causal_mask_nonzero_values"] == 0,
        "rows_normalized": xnor["attention_row_sum_max_error"] <= 1e-6,
        "zero_forward_middle": xnor["zero_forward_middle_mismatches"] == 0,
        "zero_forward_final": xnor["zero_forward_final_mismatches"] == 0,
        "zero_forward_logits": xnor["zero_forward_logit_mismatches"] == 0,
        "zero_forward_loss": xnor["zero_forward_loss_absolute_error"] == 0,
        "downstream_gradient_exact": xnor["downstream_gradient_max_error"] <= 1e-6,
        "credit_mass_exact": xnor["credit_mass_max_error"] <= 1e-6,
        "upstream_route_active": xnor["upstream_main_anchor_gradient_difference_fraction"] >= 0.20,
        "ownership_route_active": xnor["upstream_main_control_gradient_difference_fraction"] >= 0.20,
        "qk_gradient_nonzero": xnor["qk_gradient_norm"] > 0,
        "qk_gradient_finite": xnor["qk_gradient_finite"],
        "qk_signs_learn": training["main"]["relation_sign_flip_fraction"] > 0,
    }
    failures = [name for name, passed in checks.items() if not passed]
    return not failures, failures


def run(self_test):
    originals = {
        "model": G437.JointGLIM,
        "xnor": G460.q3_bitslice_audit,
        "direct": G460.q3_direct_gate,
        "card": G460.CARD,
        "output": G460.OUTPUT,
        "version": G460.CODE_VERSION,
    }
    try:
        G437.JointGLIM = Q3ZeroForwardCreditRoutingGLIM
        G460.q3_bitslice_audit = ghost_route_audit
        G460.q3_direct_gate = ghost_direct_gate
        G460.CARD = CARD
        G460.OUTPUT = OUTPUT
        G460.CODE_VERSION = CODE_VERSION
        result = G460.run(self_test)
    finally:
        G437.JointGLIM = originals["model"]
        G460.q3_bitslice_audit = originals["xnor"]
        G460.q3_direct_gate = originals["direct"]
        G460.CARD = originals["card"]
        G460.OUTPUT = originals["output"]
        G460.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_460P_SELF_TEST_PASS": "GLIM3_468P_SELF_TEST_PASS",
        "GLIM3_460P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_468P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_460P_QUALITY_FAIL_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_468P_QUALITY_FAIL_CLOSE_ZERO_FORWARD_CREDIT_ROUTING",
        "GLIM3_460P_NO_SCORE_STOP_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_468P_NO_SCORE_STOP_CLOSE_ZERO_FORWARD_CREDIT_ROUTING",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "relation_forward_state_value": 0,
            "relation_auxiliary_loss": 0,
            "token_loss_reweighting": False,
            "q3_relation_backward_destination_routing": True,
            "standard_inference_exact": True,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin explicit surrogate-credit scout with zero-forward relation and standard "
            "inference; not true objective gradient, official 101, packed speed, or no-BP"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    print(result["verdict"] if args.self_test else f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
