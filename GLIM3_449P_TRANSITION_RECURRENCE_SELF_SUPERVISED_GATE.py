#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 449P: input-derived transition-recurrence self-supervision for binary Q/K."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_448P_TRANSITION_XNOR_LEARNED_INDUCTION_GATE as G448


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_449P_전이재발_자기학습_XNOR유도주의_CARD.md"
OUTPUT = ROOT / "_glim3_449p_local" / "glim3_449p_results.json"
CODE_VERSION = "GLIM3_449P_TRANSITION_RECURRENCE_SELF_SUPERVISED_GATE_V1"
BASE_DIRECT_GATE = G437.direct_gate


def transition_labels(frames):
    previous = torch.roll(frames, shifts=1, dims=1).clone()
    previous[:, 0, :] = -1.0
    transition = torch.cat((previous, frames), dim=-1)
    equal = (transition.unsqueeze(2) == transition.unsqueeze(1)).all(dim=-1)
    length = frames.size(1)
    valid = torch.tril(
        torch.ones(length, length, dtype=torch.bool, device=frames.device), diagonal=-1
    )
    valid[:, 0] = False
    valid[:2, :] = False
    return equal, valid


def balanced_recurrence_loss(query, key, labels, valid):
    scores = torch.matmul(query, key.transpose(-2, -1)) / G437.HEAD_DIM
    mask = valid.view(1, 1, *valid.shape).expand_as(scores)
    targets = labels.view(labels.size(0), 1, *labels.shape[1:]).expand_as(scores)
    logits = scores[mask].float()
    truth = targets[mask].float()
    positives = truth.sum()
    negatives = truth.numel() - positives
    if positives <= 0 or negatives <= 0:
        return logits.sum() * 0.0
    positive_weight = (negatives / positives).detach()
    return F.binary_cross_entropy_with_logits(
        logits, truth, pos_weight=positive_weight
    )


class SelfSupervisedTransitionGLIM(G437.JointGLIM):
    def __init__(self, core, frame_table):
        super().__init__(core, frame_table)
        self.aux_relation_loss = None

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
            middle, diagnostics = self.relation(first, value_ownership_control)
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
        if self.training:
            query, key, _ = self.relation.binary_qkv(first, False)
            frames = self.base.frame_table[token_ids]
            labels, valid = transition_labels(frames)
            self.aux_relation_loss = balanced_recurrence_loss(
                query, key, labels, valid
            )
        else:
            self.aux_relation_loss = None
        if return_internal:
            return logits, first, middle, final, diagnostics
        return logits


def train_arm_with_recurrence(
    arm, model, data, seq_len, epochs, device, started
):
    relation_enabled = arm != "anchor"
    ownership_control = arm == "control"
    initial_vector = torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters()])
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
        language_sum = recurrence_sum = 0.0
        batches = 0
        for offset in range(0, len(order), G437.BATCH_SIZE):
            if time.perf_counter() - started > G437.DEADLINE_SECONDS:
                raise G437.GateError(f"deadline exceeded while training 449P {arm}")
            chosen = order[offset : offset + G437.BATCH_SIZE]
            starts = data["train_starts"][chosen]
            x, y = G437.pack(data["train_ids"], starts, seq_len, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, relation_enabled, ownership_control)
            language_loss = F.cross_entropy(
                logits[..., 1:].reshape(-1, logits.size(-1) - 1),
                y.reshape(-1) - 1,
                label_smoothing=0.10,
            )
            recurrence_loss = model.aux_relation_loss
            loss = language_loss + recurrence_loss
            if not torch.isfinite(loss):
                raise G437.GateError(f"nonfinite 449P loss in {arm}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            G437.clamp_latents(model)
            language_sum += float(language_loss.detach())
            recurrence_sum += float(recurrence_loss.detach())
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
            (final_sign[name] != initial_sign[name]).float().mean()
            for name in initial_sign
        ]).mean()),
        "nonfinite_parameters": int(sum(
            torch.count_nonzero(~p.detach().isfinite()).item() for p in model.parameters()
        )),
        "history": history,
    }


@torch.no_grad()
def recurrence_xnor_audit(model, data, seq_len, device):
    x, _ = G437.pack(data["val_ids"], data["val_starts"][:8], seq_len, device)
    first = model.base.context_layers[0](model.base.encode_ids(x), context_mode="full")
    query, key, _ = model.relation.binary_qkv(first, False)
    dot = torch.matmul(query, key.transpose(-2, -1)).round().to(torch.int64)
    matches = (query.unsqueeze(-2) == key.unsqueeze(-3)).sum(-1).to(torch.int64)
    rebuilt = 2 * matches - G437.HEAD_DIM
    labels, valid = transition_labels(model.base.frame_table[x])
    mask = valid.view(1, 1, seq_len, seq_len).expand_as(dot)
    truth = labels.view(labels.size(0), 1, seq_len, seq_len).expand_as(dot)
    scores = dot[mask].cpu().numpy()
    targets = truth[mask].cpu().numpy().astype(bool)
    pos = scores[targets]
    neg = scores[~targets]
    auc_numerator = 0.0
    for level in np.unique(scores):
        pc = np.sum(pos == level)
        auc_numerator += pc * (np.sum(neg < level) + 0.5 * np.sum(neg == level))
    auc = auc_numerator / max(len(pos) * len(neg), 1)
    return {
        "qk_dot_xnor_mismatches": int(torch.count_nonzero(dot != rebuilt)),
        "tested_scores": int(dot.numel()),
        "recurrence_positive_pairs": int(len(pos)),
        "recurrence_negative_pairs": int(len(neg)),
        "recurrence_qk_auc": float(auc),
    }


def direct_gate_with_recurrence(activation, xnor, training):
    _, failures = BASE_DIRECT_GATE(activation, xnor, training)
    if xnor["recurrence_positive_pairs"] < 1:
        failures.append("recurrence_positive_pairs")
    if xnor["recurrence_qk_auc"] < 0.75:
        failures.append("recurrence_qk_auc")
    return not failures, failures


def run(self_test: bool):
    originals = {
        "model": G437.JointGLIM,
        "train": G437.train_arm,
        "xnor": G437.xnor_audit,
        "direct": G437.direct_gate,
        "card": G448.CARD,
        "output": G448.OUTPUT,
        "version": G448.CODE_VERSION,
    }
    try:
        G437.JointGLIM = SelfSupervisedTransitionGLIM
        G437.train_arm = train_arm_with_recurrence
        G437.xnor_audit = recurrence_xnor_audit
        G437.direct_gate = direct_gate_with_recurrence
        G448.CARD = CARD
        G448.OUTPUT = OUTPUT
        G448.CODE_VERSION = CODE_VERSION
        result = G448.run(self_test)
    finally:
        G437.JointGLIM = originals["model"]
        G437.train_arm = originals["train"]
        G437.xnor_audit = originals["xnor"]
        G437.direct_gate = originals["direct"]
        G448.CARD = originals["card"]
        G448.OUTPUT = originals["output"]
        G448.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_448P_SELF_TEST_PASS": "GLIM3_449P_SELF_TEST_PASS",
        "GLIM3_448P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_449P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_448P_QUALITY_FAIL_CLOSE_LEARNED_TRANSITION_INDUCTION": "GLIM3_449P_QUALITY_FAIL_CLOSE_SELF_SUPERVISED_TRANSITION_INDUCTION",
        "GLIM3_448P_NO_SCORE_STOP_CLOSE_LEARNED_TRANSITION_INDUCTION": "GLIM3_449P_NO_SCORE_STOP_CLOSE_SELF_SUPERVISED_TRANSITION_INDUCTION",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "input_derived_recurrence_self_supervision": True,
            "future_character_used_by_relation_target": False,
            "automatic_inverse_frequency_class_weight": True,
            "relation_loss_weight": 1.0,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        G437.atomic_json(OUTPUT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_449P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("전이재발 자기학습 XNOR 유도주의 1차 품질통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
