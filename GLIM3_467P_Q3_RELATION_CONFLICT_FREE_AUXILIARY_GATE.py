#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 467P: project conflicting relational auxiliary gradients."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE as G460
import GLIM3_466P_Q3_RELATION_EQUAL_AUXILIARY_LEARNING_GATE as G466


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_467P_Q3관계_충돌제거보조학습_CARD.md"
OUTPUT = ROOT / "_glim3_467p_local" / "glim3_467p_results.json"
CODE_VERSION = "GLIM3_467P_Q3_RELATION_CONFLICT_FREE_AUXILIARY_GATE_V1"


def _clone_grads(named_parameters):
    return {
        name: None if parameter.grad is None else parameter.grad.detach().clone()
        for name, parameter in named_parameters
    }


def conflict_free_train_arm(arm, model, data, seq_len, epochs, device, started):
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
    steps = seen = conflict_steps = 0
    dot_sum = projection_error_max = 0.0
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
            named = list(model.named_parameters())
            base_loss.backward(retain_graph=arm != "anchor")
            base_grads = _clone_grads(named)
            if arm == "anchor":
                projection_error = 0.0
                dot_value = 0.0
            else:
                optimizer.zero_grad(set_to_none=True)
                relation_loss.backward()
                relation_grads = _clone_grads(named)
                dot = torch.zeros((), device=device)
                norm = torch.zeros((), device=device)
                for name, _ in named:
                    if not name.startswith("base."):
                        continue
                    g = base_grads[name]
                    r = relation_grads[name]
                    if g is not None and r is not None:
                        dot = dot + (g * r).sum()
                        norm = norm + (g * g).sum()
                conflict = bool(dot < 0)
                coefficient = dot / norm.clamp_min(1e-30) if conflict else dot * 0.0
                if conflict:
                    conflict_steps += 1
                residual_dot_total = torch.zeros((), device=device)
                for name, parameter in named:
                    g = base_grads[name]
                    r = relation_grads[name]
                    if name.startswith("base."):
                        if g is None and r is None:
                            parameter.grad = None
                        elif g is None:
                            parameter.grad = r
                        elif r is None:
                            parameter.grad = g
                        else:
                            safe_r = r - coefficient * g if conflict else r
                            parameter.grad = g + safe_r
                            if conflict:
                                residual_dot_total = residual_dot_total + (g * safe_r).sum()
                    else:
                        parameter.grad = r
                projection_error = float(residual_dot_total.abs().detach())
                dot_value = float(dot.detach())
                projection_error_max = max(projection_error_max, projection_error)
                dot_sum += dot_value
            if not torch.isfinite(base_loss) or not torch.isfinite(relation_loss):
                raise G437.GateError(f"nonfinite conflict-free loss in {arm}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            G437.clamp_latents(model)
            total_sum += float((base_loss + (0.0 if arm == "anchor" else relation_loss)).detach())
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
        "auxiliary_coefficient": 0.0 if arm == "anchor" else 1.0,
        "conflict_projection_steps": conflict_steps,
        "conflict_projection_fraction": conflict_steps / max(steps, 1),
        "mean_shared_gradient_dot": dot_sum / max(steps, 1),
        "projection_orthogonality_error_max": projection_error_max,
        "history": history,
    }


def conflict_direct_gate(activation, xnor, training):
    first_relation = training["main"]["history"][0]["mean_relation_loss"]
    last_relation = training["main"]["history"][-1]["mean_relation_loss"]
    checks = {
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "qkv_q3_exact": xnor["qkv_q3_mismatches"] == 0,
        "causal_exact": xnor["causal_mask_nonzero_values"] == 0,
        "rows_normalized": xnor["attention_row_sum_max_error"] <= 1e-6,
        "multi_source_active": xnor["multi_source_query_fraction"] >= 0.20,
        "finite": xnor["nonfinite_values"] == 0,
        "projection_fires": training["main"]["conflict_projection_fraction"] > 0,
        "projection_exact": training["main"]["projection_orthogonality_error_max"] <= 1e-6,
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
        G437.JointGLIM = G466.Q3RelationEqualAuxiliaryGLIM
        G437.train_arm = conflict_free_train_arm
        G460.q3_direct_gate = conflict_direct_gate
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
        "GLIM3_460P_SELF_TEST_PASS": "GLIM3_467P_SELF_TEST_PASS",
        "GLIM3_460P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_467P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_460P_QUALITY_FAIL_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_467P_QUALITY_FAIL_CLOSE_CONFLICT_FREE_AUXILIARY",
        "GLIM3_460P_NO_SCORE_STOP_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_467P_NO_SCORE_STOP_CLOSE_CONFLICT_FREE_AUXILIARY",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "relation_used_at_inference": False,
            "standard_inference_exact": True,
            "q3_relation_auxiliary_coefficient": 1.0,
            "shared_gradient_conflict_projection": True,
            "human_gradient_labels": False,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin conflict-free relational auxiliary scout with standard inference; not "
            "official 101, packed speed, no-BP, or semantic-understanding promotion"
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
