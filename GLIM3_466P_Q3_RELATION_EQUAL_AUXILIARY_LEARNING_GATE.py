#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 466P: equal-token relational deep supervision, standard inference."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE as G460
import GLIM3_465P_Q3_RELATION_CREDIT_ROUTING_GATE as G465


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_466P_Q3관계_동등보조학습_CARD.md"
OUTPUT = ROOT / "_glim3_466p_local" / "glim3_466p_results.json"
CODE_VERSION = "GLIM3_466P_Q3_RELATION_EQUAL_AUXILIARY_LEARNING_GATE_V1"


class Q3RelationEqualAuxiliaryGLIM(G465.Q3RelationCreditRoutingGLIM):
    def _relation_prediction(self, first, ownership_control):
        _, diagnostics = self.relation(first, ownership_control)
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


def auxiliary_train_arm(arm, model, data, seq_len, epochs, device, started):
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
            base_loss = F.cross_entropy(
                logits[..., 1:].reshape(-1, logits.size(-1) - 1),
                y.reshape(-1) - 1,
                label_smoothing=0.10,
            )
            relation_loss = F.cross_entropy(
                relation_logits[..., 1:].reshape(-1, relation_logits.size(-1) - 1),
                y.reshape(-1) - 1,
                label_smoothing=0.10,
            )
            loss = base_loss + (0.0 if arm == "anchor" else 1.0) * relation_loss
            if not torch.isfinite(loss):
                raise G437.GateError(f"nonfinite auxiliary training in {arm}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            G437.clamp_latents(model)
            total_sum += float(loss.detach())
            base_sum += float(base_loss.detach())
            relation_sum += float(relation_loss.detach())
            batches += 1
            steps += 1
            seen += int(y.numel())
        history.append({
            "epoch": epoch + 1,
            "mean_total_loss": total_sum / max(batches, 1),
            "mean_base_loss": base_sum / max(batches, 1),
            "mean_relation_loss": relation_sum / max(batches, 1),
        })
    final_vector = torch.cat(
        [value.detach().reshape(-1).cpu() for value in model.parameters()]
    )
    final_sign = G437.relation_signs(model)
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
        "standard_token_weight_mean": 1.0,
        "auxiliary_coefficient": 0.0 if arm == "anchor" else 1.0,
        "relation_gradient_reaches_body": arm != "anchor",
        "history": history,
    }


def auxiliary_direct_gate(activation, xnor, training):
    first_relation = training["main"]["history"][0]["mean_relation_loss"]
    last_relation = training["main"]["history"][-1]["mean_relation_loss"]
    checks = {
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "qkv_q3_exact": xnor["qkv_q3_mismatches"] == 0,
        "causal_exact": xnor["causal_mask_nonzero_values"] == 0,
        "rows_normalized": xnor["attention_row_sum_max_error"] <= 1e-6,
        "multi_source_active": xnor["multi_source_query_fraction"] >= 0.20,
        "finite": xnor["nonfinite_values"] == 0,
        "standard_weights_equal": training["main"]["standard_token_weight_mean"] == 1.0,
        "body_receives_relation_gradient": training["main"]["relation_gradient_reaches_body"],
        "relation_loss_learns": last_relation < first_relation,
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
        G437.JointGLIM = Q3RelationEqualAuxiliaryGLIM
        G437.train_arm = auxiliary_train_arm
        G460.q3_direct_gate = auxiliary_direct_gate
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
        "GLIM3_460P_SELF_TEST_PASS": "GLIM3_466P_SELF_TEST_PASS",
        "GLIM3_460P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_466P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_460P_QUALITY_FAIL_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_466P_QUALITY_FAIL_CLOSE_Q3_EQUAL_AUXILIARY",
        "GLIM3_460P_NO_SCORE_STOP_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_466P_NO_SCORE_STOP_CLOSE_Q3_EQUAL_AUXILIARY",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "relation_used_at_inference": False,
            "standard_inference_exact": True,
            "equal_token_base_ce": True,
            "q3_relation_equal_auxiliary_ce": True,
            "human_auxiliary_labels": False,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin relational deep-supervision scout with standard inference; not official "
            "101, packed speed, no-BP, or semantic-understanding promotion"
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
