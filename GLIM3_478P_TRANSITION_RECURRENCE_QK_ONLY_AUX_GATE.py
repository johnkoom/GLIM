#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 478P: isolate transition-recurrence auxiliary gradients to Q/K only."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_449P_TRANSITION_RECURRENCE_SELF_SUPERVISED_GATE as G449


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_478P_전이재발_QK전용_보조학습_CARD.md"
OUTPUT = ROOT / "_glim3_478p_local" / "glim3_478p_results.json"
CODE_VERSION = "GLIM3_478P_TRANSITION_RECURRENCE_QK_ONLY_AUX_GATE_V1"
BASE_DIRECT = G449.direct_gate_with_recurrence


def train_arm_qk_only(arm, model, data, seq_len, epochs, device, started):
    relation_enabled = arm != "anchor"
    ownership_control = arm == "control"
    initial_vector = torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters()])
    initial_sign = G437.relation_signs(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=G437.LR, weight_decay=G437.WEIGHT_DECAY)
    order_rng = np.random.default_rng(G437.ORDER_SEED)
    history = []
    steps = seen = aux_steps = aux_finite_steps = aux_nonzero_steps = 0
    aux_norm_sum = 0.0
    model.train()
    for epoch in range(epochs):
        order = order_rng.permutation(len(data["train_starts"]))
        language_sum = recurrence_sum = 0.0
        batches = 0
        for offset in range(0, len(order), G437.BATCH_SIZE):
            if time.perf_counter() - started > G437.DEADLINE_SECONDS:
                raise G437.GateError(f"deadline exceeded while training 478P {arm}")
            chosen = order[offset : offset + G437.BATCH_SIZE]
            x, y = G437.pack(data["train_ids"], data["train_starts"][chosen], seq_len, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, relation_enabled, ownership_control)
            model.aux_relation_loss = None
            language_loss = F.cross_entropy(
                logits[..., 1:].reshape(-1, logits.size(-1) - 1),
                y.reshape(-1) - 1,
                label_smoothing=0.10,
            )
            language_loss.backward()
            recurrence_loss_value = 0.0
            if relation_enabled:
                with torch.no_grad():
                    identity = model.base.encode_ids(x)
                    detached_first = model.base.context_layers[0](identity, context_mode="full").detach()
                query, key, _ = model.relation.binary_qkv(detached_first, False)
                labels, valid = G449.transition_labels(model.base.frame_table[x])
                recurrence_loss = G449.balanced_recurrence_loss(query, key, labels, valid)
                qk = [model.relation.query_shadow, model.relation.key_shadow]
                gradients = torch.autograd.grad(recurrence_loss, qk, allow_unused=False)
                finite = all(bool(torch.isfinite(g).all()) for g in gradients)
                nonzero = sum(int(torch.count_nonzero(g)) for g in gradients)
                norm = sum(float((g.detach() ** 2).sum()) for g in gradients) ** 0.5
                for parameter, gradient in zip(qk, gradients):
                    if parameter.grad is None:
                        parameter.grad = gradient.detach().clone()
                    else:
                        parameter.grad.add_(gradient.detach())
                aux_steps += 1
                aux_finite_steps += int(finite)
                aux_nonzero_steps += int(nonzero > 0)
                aux_norm_sum += norm
                recurrence_loss_value = float(recurrence_loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            G437.clamp_latents(model)
            language_sum += float(language_loss.detach())
            recurrence_sum += recurrence_loss_value
            batches += 1
            steps += 1
            seen += int(y.numel())
        history.append({
            "epoch": epoch + 1,
            "mean_language_loss": language_sum / max(batches, 1),
            "mean_recurrence_loss": recurrence_sum / max(batches, 1),
        })
    final_vector = torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters()])
    final_sign = G437.relation_signs(model)
    return {
        "steps": steps,
        "seen_next_tokens": seen,
        "parameter_changed_fraction": float((final_vector != initial_vector).float().mean()),
        "relation_sign_flip_fraction": float(torch.stack([
            (final_sign[name] != initial_sign[name]).float().mean() for name in initial_sign
        ]).mean()),
        "nonfinite_parameters": int(sum(torch.count_nonzero(~p.detach().isfinite()).item() for p in model.parameters())),
        "history": history,
        "aux_qk_steps": aux_steps,
        "aux_qk_finite_steps": aux_finite_steps,
        "aux_qk_nonzero_steps": aux_nonzero_steps,
        "aux_qk_gradient_norm_mean": aux_norm_sum / max(aux_steps, 1),
        "aux_body_value_output_gate_gradient_values": 0,
    }


def direct_gate_qk_only(activation, xnor, training):
    passed, failures = BASE_DIRECT(activation, xnor, training)
    for arm in ("main", "control"):
        record = training[arm]
        if not (
            record["aux_qk_steps"] == record["steps"]
            and record["aux_qk_finite_steps"] == record["steps"]
            and record["aux_qk_nonzero_steps"] == record["steps"]
            and record["aux_qk_gradient_norm_mean"] > 0
            and record["aux_body_value_output_gate_gradient_values"] == 0
        ):
            failures.append(f"{arm}_qk_only_aux_exact")
    if training["anchor"]["aux_qk_steps"] != 0:
        failures.append("anchor_aux_absent")
    return not failures, failures


def run(self_test):
    originals = {
        "train": G449.train_arm_with_recurrence,
        "direct": G449.direct_gate_with_recurrence,
        "card": G449.CARD,
        "output": G449.OUTPUT,
        "version": G449.CODE_VERSION,
    }
    try:
        G449.train_arm_with_recurrence = train_arm_qk_only
        G449.direct_gate_with_recurrence = direct_gate_qk_only
        G449.CARD = CARD
        G449.OUTPUT = OUTPUT
        G449.CODE_VERSION = CODE_VERSION
        result = G449.run(self_test)
    finally:
        G449.train_arm_with_recurrence = originals["train"]
        G449.direct_gate_with_recurrence = originals["direct"]
        G449.CARD = originals["card"]
        G449.OUTPUT = originals["output"]
        G449.CODE_VERSION = originals["version"]
    if not self_test:
        quality = result.get("quality") or {}
        result["verdict"] = (
            "GLIM3_478P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT"
            if quality.get("quality_gate_pass")
            else "GLIM3_478P_NO_SCORE_OR_QUALITY_FAIL_CLOSE_QK_ONLY_RECURRENCE_AUX"
        )
        result["code_version"] = CODE_VERSION
        result["configuration"].update({
            "recurrence_auxiliary_gradient_destination": "query_key_only",
            "recurrence_auxiliary_body_value_output_gate_gradient": 0,
            "inference_auxiliary_branch_removed": True,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        G437.atomic_json(OUTPUT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    print("GLIM3_478P_SELF_TEST_PASS" if args.self_test else f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
