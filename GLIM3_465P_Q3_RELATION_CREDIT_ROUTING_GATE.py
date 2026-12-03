#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 465P: Q3 relation routes training credit but never enters inference."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE as G460


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_465P_Q3관계_오차배분주의_CARD.md"
OUTPUT = ROOT / "_glim3_465p_local" / "glim3_465p_results.json"
CODE_VERSION = "GLIM3_465P_Q3_RELATION_CREDIT_ROUTING_GATE_V1"


class Q3RelationCreditRoutingGLIM(G437.JointGLIM):
    def _standard(self, token_ids):
        identity = self.base.encode_ids(token_ids)
        first = self.base.context_layers[0](identity, context_mode="full")
        final = self.base.context_layers[1](first, context_mode="full")
        logits = self.base.score_states(final)
        return logits, first, final

    def _relation_prediction(self, first, ownership_control):
        _, diagnostics = self.relation(first.detach(), ownership_control)
        relation_word = diagnostics["relation_word"]
        prototypes, frame_bias = self.base.output_register()
        relation_logits = torch.matmul(
            relation_word, prototypes.detach().transpose(0, 1)
        ) / self.core.power_of_two_divisor(G437.DIM)
        relation_logits = (
            relation_logits
            + frame_bias.detach()
            + self.base.output_mask.detach().to(relation_logits.dtype)
        )
        return relation_logits, relation_word, diagnostics

    def training_outputs(self, token_ids, ownership_control):
        logits, first, final = self._standard(token_ids)
        relation_logits, relation_word, diagnostics = self._relation_prediction(
            first, ownership_control
        )
        return logits, relation_logits, first, relation_word, final, diagnostics

    def forward(
        self,
        token_ids,
        relation_enabled: bool,
        value_ownership_control: bool = False,
        return_internal: bool = False,
    ):
        logits, first, final = self._standard(token_ids)
        if relation_enabled:
            _, relation_word, diagnostics = self._relation_prediction(
                first, value_ownership_control
            )
            diagnostics = dict(diagnostics)
            diagnostics["mid_state_change"] = (relation_word != 0).float().mean()
            diagnostics["finite"] = diagnostics["finite"] & torch.isfinite(logits).all()
        else:
            relation_word = torch.zeros_like(first)
            diagnostics = {
                "relation": None,
                "relation_word": relation_word,
                "gate": torch.zeros(G437.DIM, device=first.device),
                "selected_fraction": torch.zeros((), device=first.device),
                "mid_state_change": torch.zeros((), device=first.device),
                "finite": torch.isfinite(logits).all(),
            }
        if return_internal:
            return logits, first, relation_word, final, diagnostics
        return logits


def credit_train_arm(arm, model, data, seq_len, epochs, device, started):
    ownership_control = arm == "control"
    initial_vector = torch.cat(
        [value.detach().reshape(-1).cpu() for value in model.parameters()]
    )
    initial_sign = G437.relation_signs(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=G437.LR, weight_decay=G437.WEIGHT_DECAY
    )
    order_rng = np.random.default_rng(G437.ORDER_SEED)
    history = []
    steps = seen = 0
    weight_sum = weight_square_sum = weight_count = 0.0
    weight_min = float("inf")
    weight_max = float("-inf")
    model.train()
    for epoch in range(epochs):
        order = order_rng.permutation(len(data["train_starts"]))
        total_sum = base_sum = relation_sum = 0.0
        batches = 0
        for offset in range(0, len(order), G437.BATCH_SIZE):
            if time.perf_counter() - started > G437.DEADLINE_SECONDS:
                raise G437.GateError(f"deadline exceeded while training {arm}")
            chosen = order[offset : offset + G437.BATCH_SIZE]
            x, y = G437.pack(data["train_ids"], data["train_starts"][chosen], seq_len, device)
            optimizer.zero_grad(set_to_none=True)
            logits, relation_logits, _, _, _, _ = model.training_outputs(
                x, ownership_control
            )
            base_token = F.cross_entropy(
                logits[..., 1:].reshape(-1, logits.size(-1) - 1),
                y.reshape(-1) - 1,
                reduction="none",
                label_smoothing=0.10,
            )
            relation_token = F.cross_entropy(
                relation_logits[..., 1:].reshape(-1, relation_logits.size(-1) - 1),
                y.reshape(-1) - 1,
                reduction="none",
                label_smoothing=0.10,
            )
            if arm == "anchor":
                credit = torch.ones_like(relation_token)
            else:
                credit = torch.softmax(-relation_token.detach(), dim=0) * relation_token.numel()
            base_loss = (credit * base_token).mean()
            relation_loss = relation_token.mean()
            loss = base_loss + relation_loss
            if not torch.isfinite(loss) or not torch.isfinite(credit).all():
                raise G437.GateError(f"nonfinite credit training in {arm}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            G437.clamp_latents(model)
            detached = credit.detach()
            weight_sum += float(detached.sum())
            weight_square_sum += float((detached * detached).sum())
            weight_count += float(detached.numel())
            weight_min = min(weight_min, float(detached.min()))
            weight_max = max(weight_max, float(detached.max()))
            total_sum += float(loss.detach())
            base_sum += float(base_loss.detach())
            relation_sum += float(relation_loss.detach())
            batches += 1
            steps += 1
            seen += int(y.numel())
        history.append({
            "epoch": epoch + 1,
            "mean_total_loss": total_sum / max(batches, 1),
            "mean_weighted_base_loss": base_sum / max(batches, 1),
            "mean_relation_loss": relation_sum / max(batches, 1),
        })
    final_vector = torch.cat(
        [value.detach().reshape(-1).cpu() for value in model.parameters()]
    )
    final_sign = G437.relation_signs(model)
    mean_weight = weight_sum / max(weight_count, 1.0)
    variance = weight_square_sum / max(weight_count, 1.0) - mean_weight * mean_weight
    return {
        "steps": steps,
        "seen_next_tokens": seen,
        "parameter_changed_fraction": float((final_vector != initial_vector).float().mean()),
        "relation_sign_flip_fraction": float(torch.stack([
            (final_sign[name] != initial_sign[name]).float().mean()
            for name in initial_sign
        ]).mean()),
        "nonfinite_parameters": int(sum(
            torch.count_nonzero(~parameter.detach().isfinite()).item()
            for parameter in model.parameters()
        )),
        "credit_weight_mean": mean_weight,
        "credit_weight_std": float(max(variance, 0.0) ** 0.5),
        "credit_weight_min": weight_min,
        "credit_weight_max": weight_max,
        "credit_detached_from_body": True,
        "relation_input_detached_from_body": True,
        "history": history,
    }


def credit_direct_gate(activation, xnor, training):
    checks = {
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "qkv_q3_exact": xnor["qkv_q3_mismatches"] == 0,
        "causal_exact": xnor["causal_mask_nonzero_values"] == 0,
        "rows_normalized": xnor["attention_row_sum_max_error"] <= 1e-6,
        "multi_source_active": xnor["multi_source_query_fraction"] >= 0.20,
        "finite": xnor["nonfinite_values"] == 0,
        "credit_mean_exact": abs(training["main"]["credit_weight_mean"] - 1.0) <= 1e-6,
        "credit_nonuniform": training["main"]["credit_weight_std"] >= 0.05,
        "credit_detached": training["main"]["credit_detached_from_body"],
        "relation_input_detached": training["main"]["relation_input_detached_from_body"],
        "ownership_changes_state": activation["main_control_final_q3_difference_fraction"] >= 0.05,
        "ownership_changes_argmax": activation["main_control_argmax_difference_fraction"] >= 0.05,
        "main_changes_argmax": activation["main_anchor_argmax_difference_fraction"] >= 0.05,
        "qkv_signs_learn": training["main"]["relation_sign_flip_fraction"] > 0,
    }
    failures = [name for name, passed in checks.items() if not passed]
    return not failures, failures


def run(self_test):
    originals = {
        "model": G437.JointGLIM,
        "train": G437.train_arm,
        "direct": G460.q3_direct_gate,
        "card": G460.CARD,
        "output": G460.OUTPUT,
        "version": G460.CODE_VERSION,
    }
    try:
        G437.JointGLIM = Q3RelationCreditRoutingGLIM
        G437.train_arm = credit_train_arm
        G460.q3_direct_gate = credit_direct_gate
        G460.CARD = CARD
        G460.OUTPUT = OUTPUT
        G460.CODE_VERSION = CODE_VERSION
        result = G460.run(self_test)
    finally:
        G437.JointGLIM = originals["model"]
        G437.train_arm = originals["train"]
        G460.q3_direct_gate = originals["direct"]
        G460.CARD = originals["card"]
        G460.OUTPUT = originals["output"]
        G460.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_460P_SELF_TEST_PASS": "GLIM3_465P_SELF_TEST_PASS",
        "GLIM3_460P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_465P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_460P_QUALITY_FAIL_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_465P_QUALITY_FAIL_CLOSE_Q3_CREDIT_ROUTING",
        "GLIM3_460P_NO_SCORE_STOP_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_465P_NO_SCORE_STOP_CLOSE_Q3_CREDIT_ROUTING",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "relation_used_at_inference": False,
            "standard_inference_state_and_operations": True,
            "q3_relation_training_credit_only": True,
            "human_credit_labels": False,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin Q3 relation credit-routing scout; inference is the standard small GLIM, "
            "not official 101, packed-speed, no-BP, or semantic-understanding promotion"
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
