#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 458P: predictive-frame similarity teaches binary attention Q/K only."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_457R_XNOR_Q3_VALUE_PARTIAL_BINARY_ATTENTION_GATE as G457


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_458P_미래프레임닮음_자기학습주의_CARD.md"
OUTPUT = ROOT / "_glim3_458p_local" / "glim3_458p_results.json"
CODE_VERSION = "GLIM3_458P_FUTURE_FRAME_SIMILARITY_SELF_SUPERVISED_ATTENTION_GATE_V1"
BASE_AUDIT = G457.partial_binary_audit
BASE_DIRECT_GATE = G457.partial_direct_gate


def predictive_similarity_loss(model, first, targets, ownership_control: bool):
    query, key, _ = model.relation.binary_qkv(first.detach(), False)
    predicted = (torch.matmul(query, key.transpose(-2,-1)) + G437.HEAD_DIM) / (2*G437.HEAD_DIM)
    frames = model.base.frame_table[targets].float().mul(2).sub(1)
    if ownership_control:
        frames = torch.roll(frames, shifts=1, dims=0)
    target = (torch.matmul(frames, frames.transpose(-2,-1)) + 58.0) / 116.0
    target = target.unsqueeze(1).expand(-1, G437.HEADS, -1, -1)
    length = targets.size(1)
    causal = torch.tril(torch.ones(length,length,dtype=torch.bool,device=targets.device), diagonal=-1)
    return F.mse_loss(predicted.masked_select(causal), target.masked_select(causal))


def train_arm_predictive(arm, model, data, seq_len, epochs, device, started):
    relation_enabled = arm != "anchor"
    ownership_control = arm == "control"
    initial_vector = torch.cat([v.detach().reshape(-1).cpu() for v in model.parameters()])
    initial_sign = G437.relation_signs(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=G437.LR, weight_decay=G437.WEIGHT_DECAY)
    order_rng = np.random.default_rng(G437.ORDER_SEED)
    history = []
    steps = seen = 0
    model.train()
    for epoch in range(epochs):
        order = order_rng.permutation(len(data["train_starts"]))
        loss_sum = aux_sum = 0.0
        batches = 0
        for offset in range(0, len(order), G437.BATCH_SIZE):
            if time.perf_counter() - started > G437.DEADLINE_SECONDS:
                raise G437.GateError(f"deadline exceeded while training {arm}")
            chosen = order[offset:offset+G437.BATCH_SIZE]
            x, y = G437.pack(data["train_ids"], data["train_starts"][chosen], seq_len, device)
            optimizer.zero_grad(set_to_none=True)
            logits, first, _, _, _ = model(x, relation_enabled, ownership_control, True)
            language = F.cross_entropy(
                logits[...,1:].reshape(-1, logits.size(-1)-1), y.reshape(-1)-1,
                label_smoothing=0.10,
            )
            auxiliary = (
                predictive_similarity_loss(model, first, y, ownership_control)
                if relation_enabled else language.new_zeros(())
            )
            loss = language + auxiliary
            if not torch.isfinite(loss):
                raise G437.GateError(f"nonfinite training loss in {arm}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            G437.clamp_latents(model)
            loss_sum += float(language.detach())
            aux_sum += float(auxiliary.detach())
            batches += 1
            steps += 1
            seen += int(y.numel())
        history.append({
            "epoch": epoch+1,
            "mean_training_loss": loss_sum/max(batches,1),
            "mean_predictive_similarity_loss": aux_sum/max(batches,1),
        })
    final_vector = torch.cat([v.detach().reshape(-1).cpu() for v in model.parameters()])
    final_sign = G437.relation_signs(model)
    return {
        "steps": steps,
        "seen_next_tokens": seen,
        "parameter_changed_fraction": float((final_vector != initial_vector).float().mean()),
        "relation_sign_flip_fraction": float(torch.stack([
            (final_sign[name] != initial_sign[name]).float().mean() for name in initial_sign
        ]).mean()),
        "nonfinite_parameters": int(sum(
            torch.count_nonzero(~p.detach().isfinite()).item() for p in model.parameters()
        )),
        "history": history,
    }


@torch.no_grad()
def predictive_audit(model, data, seq_len, device):
    result = BASE_AUDIT(model, data, seq_len, device)
    x, y = G437.pack(data["val_ids"], data["val_starts"][:4], seq_len, device)
    first = model.base.context_layers[0](model.base.encode_ids(x), context_mode="full")
    query, key, _ = model.relation.binary_qkv(first, False)
    predicted = ((torch.matmul(query,key.transpose(-2,-1)) + G437.HEAD_DIM) / (2*G437.HEAD_DIM)).mean(1)
    frames = model.base.frame_table[y].float().mul(2).sub(1)
    target = (torch.matmul(frames,frames.transpose(-2,-1)) + 58.0) / 116.0
    causal = torch.tril(torch.ones(seq_len,seq_len,dtype=torch.bool,device=device), diagonal=-1)
    p = predicted.masked_select(causal).float()
    t = target.masked_select(causal).float()
    p = p - p.mean()
    t = t - t.mean()
    correlation = (p*t).mean() / (p.square().mean().sqrt()*t.square().mean().sqrt()).clamp_min(1e-12)
    result.update({
        "future_similarity_variance": float(t.square().mean()),
        "qk_future_similarity_correlation": float(correlation),
        "tested_predictive_pairs": int(t.numel()),
    })
    return result


def predictive_direct_gate(activation, xnor, training):
    base_pass, failures = BASE_DIRECT_GATE(activation, xnor, training)
    del base_pass
    checks = {
        "future_teacher_varies": xnor["future_similarity_variance"] > 0,
        "qk_tracks_future_similarity": xnor["qk_future_similarity_correlation"] > 0,
        "predictive_qk_learns": training["main"]["relation_sign_flip_fraction"] > 0,
    }
    failures = list(failures) + [name for name, passed in checks.items() if not passed]
    return not failures, failures


def run(self_test: bool):
    originals = {
        "train": G437.train_arm,
        "xnor": G457.partial_binary_audit,
        "direct": G457.partial_direct_gate,
        "card": G457.CARD,
        "output": G457.OUTPUT,
        "version": G457.CODE_VERSION,
    }
    try:
        G437.train_arm = train_arm_predictive
        G457.partial_binary_audit = predictive_audit
        G457.partial_direct_gate = predictive_direct_gate
        G457.CARD = CARD
        G457.OUTPUT = OUTPUT
        G457.CODE_VERSION = CODE_VERSION
        result = G457.run(self_test)
    finally:
        G437.train_arm = originals["train"]
        G457.partial_binary_audit = originals["xnor"]
        G457.partial_direct_gate = originals["direct"]
        G457.CARD = originals["card"]
        G457.OUTPUT = originals["output"]
        G457.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_457R_SELF_TEST_PASS": "GLIM3_458P_SELF_TEST_PASS",
        "GLIM3_457R_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_458P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_457R_QUALITY_FAIL_CLOSE_MULTI_ATTENTION": "GLIM3_458P_QUALITY_FAIL",
        "GLIM3_457R_NO_SCORE_STOP_CLOSE_MULTI_ATTENTION": "GLIM3_458P_NO_SCORE_STOP",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "predictive_similarity_self_supervision": True,
            "teacher": "natural_next_glim58_pair_similarity",
            "auxiliary_gradient_to_body": False,
            "auxiliary_loss_weight": 1.0,
            "control_teacher_ownership_rolled_across_documents": True,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin predictive-QK self-supervision scout with float softmax; not fully-binary "
            "attention, not packed speed, and no official 58/66/38 claim before independent validation"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_458P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("미래프레임닮음 자기학습주의 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
