#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 480P: train only the output register to be invariant to true Q3 relation views."""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE as G460


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_480P_Q3관계_출력등록기_불변학습_CARD.md"
OUTPUT = ROOT / "_glim3_480p_local" / "glim3_480p_results.json"
CODE_VERSION = "GLIM3_480P_Q3_RELATION_OUTPUT_REGISTER_INVARIANCE_GATE_V1"
TRAIN_WINDOWS = 448
DIRECT_WINDOWS = 32
QUALITY_WINDOWS = 224


def digest(module):
    return G437.tensor_digest(module.state_dict())


def states(model, x, relation_enabled, ownership=False):
    identity = model.base.encode_ids(x)
    first = model.base.context_layers[0](identity, context_mode="full")
    if relation_enabled:
        middle, diagnostics = model.relation(first, ownership)
    else:
        middle = first
        diagnostics = None
    final = model.base.context_layers[1](middle, context_mode="full")
    return final, diagnostics


def train_base_arm(arm, model, data, seq_len, epochs, device, started):
    return G437.train_arm(arm, model, data, seq_len, epochs, device, started)


def train_register(arm, model, data, seq_len, epochs, device, started):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    parameters = list(model.base.output_register.parameters())
    for parameter in parameters:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(parameters, lr=G437.LR, weight_decay=G437.WEIGHT_DECAY)
    rng = np.random.default_rng(G437.ORDER_SEED)
    initial = digest(model.base.output_register)
    frozen_before = hashlib.sha256((digest(model.base.input_compiler) + digest(model.base.context_layers) + digest(model.relation)).encode()).hexdigest()
    steps = finite_steps = nonzero_steps = reads = 0
    loss_hex = []
    model.train()
    for epoch in range(epochs):
        order = rng.permutation(len(data["train_starts"]))
        for offset in range(0, len(order), G437.BATCH_SIZE):
            if time.perf_counter() - started > G437.DEADLINE_SECONDS:
                raise G437.GateError(f"480P deadline in {arm}")
            chosen = order[offset:offset + G437.BATCH_SIZE]
            x, y = G437.pack(data["train_ids"], data["train_starts"][chosen], seq_len, device)
            with torch.no_grad():
                standard, _ = states(model, x, False)
                if arm == "main":
                    second, _ = states(model, x, True, False)
                elif arm == "control":
                    second, _ = states(model, x, True, True)
                else:
                    second = standard
            optimizer.zero_grad(set_to_none=True)
            logits_a = model.base.score_states(standard.detach())
            logits_b = model.base.score_states(second.detach())
            target = y.reshape(-1) - 1
            loss = 0.5 * F.cross_entropy(
                logits_a[..., 1:].reshape(-1, logits_a.size(-1) - 1), target, label_smoothing=0.10
            ) + 0.5 * F.cross_entropy(
                logits_b[..., 1:].reshape(-1, logits_b.size(-1) - 1), target, label_smoothing=0.10
            )
            loss.backward()
            finite = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in parameters)
            nonzero = sum(int(torch.count_nonzero(p.grad)) for p in parameters if p.grad is not None)
            finite_steps += int(finite)
            nonzero_steps += int(nonzero > 0)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            G437.clamp_latents(model)
            steps += 1
            reads += int(y.numel()) * 2
            loss_hex.append(float(loss.detach()).hex())
    frozen_after = hashlib.sha256((digest(model.base.input_compiler) + digest(model.base.context_layers) + digest(model.relation)).encode()).hexdigest()
    return {
        "steps": steps,
        "objective_reads": reads,
        "finite_gradient_steps": finite_steps,
        "nonzero_gradient_steps": nonzero_steps,
        "initial_register_digest": initial,
        "final_register_digest": digest(model.base.output_register),
        "frozen_digest_preserved": frozen_before == frozen_after,
        "loss_hex": loss_hex,
    }


@torch.no_grad()
def direct_audit(models, data, seq_len, device):
    x, _ = G437.pack(data["val_ids"], data["val_starts"][:DIRECT_WINDOWS], seq_len, device)
    standard, _ = states(models["main"], x, False)
    real, diag = states(models["main"], x, True, False)
    rolled, _ = states(models["main"], x, True, True)
    total = standard.numel()
    register_vectors = {
        arm: torch.cat([p.detach().reshape(-1).cpu() for p in model.base.output_register.parameters()])
        for arm, model in models.items() if arm != "clean"
    }
    return {
        "relation_standard_state_difference_fraction": float((real != standard).float().mean()),
        "real_rolled_state_difference_fraction": float((real != rolled).float().mean()),
        "main_control_register_difference_fraction": float((register_vectors["main"] != register_vectors["control"]).float().mean()),
        "main_anchor_register_difference_fraction": float((register_vectors["main"] != register_vectors["invariance_anchor"]).float().mean()),
        "finite": bool(torch.isfinite(real).all() and torch.isfinite(rolled).all()),
        "tested_state_values": total,
        "selected_fraction": float(diag["selected_fraction"]),
    }


@torch.no_grad()
def evaluate(models, data, seq_len, device, started):
    starts_all = data["val_starts"][DIRECT_WINDOWS:DIRECT_WINDOWS + QUALITY_WINDOWS]
    per = {arm: {"bpc": [], "accuracy": []} for arm in models}
    for offset in range(0, len(starts_all), G437.BATCH_SIZE):
        if time.perf_counter() - started > G437.DEADLINE_SECONDS:
            raise G437.GateError("480P deadline in quality")
        starts_now = starts_all[offset:offset + G437.BATCH_SIZE]
        x, y = G437.pack(data["val_ids"], starts_now, seq_len, device)
        for arm, model in models.items():
            final, _ = states(model, x, False)
            logits = model.base.score_states(final)
            losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").view_as(y)
            per[arm]["bpc"].append((losses.mean(1) / math.log(2)).cpu().numpy())
            per[arm]["accuracy"].append((logits.argmax(-1) == y).float().mean(1).cpu().numpy())
    arrays = {arm: {key: np.concatenate(values).astype(np.float64) for key, values in record.items()} for arm, record in per.items()}
    rng = np.random.default_rng(G437.BOOTSTRAP_SEED)
    indices = rng.integers(0, QUALITY_WINDOWS, size=(G437.BOOTSTRAP_REPS, QUALITY_WINDOWS))
    comparisons = {}
    for other in ("control", "invariance_anchor", "clean"):
        difference = arrays["main"]["bpc"] - arrays[other]["bpc"]
        boot = difference[indices].mean(1)
        comparisons[other] = {
            "bpc_improvement": float(-difference.mean()),
            "window_net_win_percentage_points": 100 * (float(np.mean(difference < 0)) - float(np.mean(difference > 0))),
            "bootstrap_95_interval": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        }
    arms = {arm: {"bpc": float(v["bpc"].mean()), "accuracy": float(v["accuracy"].mean())} for arm, v in arrays.items()}
    passed = all(
        comparisons[o]["bpc_improvement"] >= 0.01
        and arms["main"]["accuracy"] >= arms[o]["accuracy"]
        and comparisons[o]["window_net_win_percentage_points"] >= 10
        and comparisons[o]["bootstrap_95_interval"][1] < 0
        for o in comparisons
    )
    return {"arms": arms, "comparisons": comparisons, "quality_gate_pass": passed}


def run(self_test=False):
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise G437.GateError("480P requires CUDA")
    device = torch.device("cuda")
    core = G437.import_file(G437.CORE_PATH, "glim3_480_core")
    core.DEVICE = device
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    payload = torch.load(G437.CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    char2idx = payload["char2idx"]
    idx2char = {index: char for char, index in char2idx.items()}
    frame_table = core.build_frame_table(idx2char)
    train_windows = 4 if self_test else TRAIN_WINDOWS
    val_windows = 4 if self_test else DIRECT_WINDOWS + QUALITY_WINDOWS
    seq_len = 8 if self_test else G437.SEQ_LEN
    epochs = 1 if self_test else G437.EPOCHS
    data = G437.load_data(char2idx, train_windows, val_windows, seq_len)
    torch.manual_seed(G437.INIT_SEED)
    torch.cuda.manual_seed_all(G437.INIT_SEED)
    original_relation = G437.JointBinaryRelation
    G437.JointBinaryRelation = G460.Q3BitSliceMultiAttention
    try:
        template = G437.JointGLIM(core, frame_table)
        initial = copy.deepcopy(template.state_dict())
        relation_model = G437.make_model(core, frame_table, initial, device)
        clean = G437.make_model(core, frame_table, initial, device)
        relation_training = G437.train_arm("main", relation_model, data, seq_len, epochs, device, started)
        clean_training = G437.train_arm("anchor", clean, data, seq_len, epochs, device, started)
        xnor = G460.q3_bitslice_audit(relation_model, data, seq_len, device)
        trained_relation_state = copy.deepcopy(relation_model.state_dict())
        adapted = {
            arm: G437.make_model(core, frame_table, trained_relation_state, device)
            for arm in ("main", "control", "invariance_anchor")
        }
        initial_register_equal = len({digest(m.base.output_register) for m in adapted.values()}) == 1
        register_training = {arm: train_register(arm, model, data, seq_len, epochs, device, started) for arm, model in adapted.items()}
        models = {**adapted, "clean": clean}
    finally:
        G437.JointBinaryRelation = original_relation
    if self_test:
        result = {"verdict": "GLIM3_480P_SELF_TEST_PASS", "xnor": xnor, "register_training": register_training}
        G437.atomic_json(OUTPUT.with_name("glim3_480p_self_test.json"), result)
        return result
    audit = direct_audit(models, data, seq_len, device)
    direct_checks = {
        "initial_register_equal": initial_register_equal,
        "frozen_exact": all(v["frozen_digest_preserved"] for v in register_training.values()),
        "register_gradients": all(v["finite_gradient_steps"] == v["steps"] == 112 and v["nonzero_gradient_steps"] == v["steps"] for v in register_training.values()),
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "q3_values_exact": xnor["qkv_q3_mismatches"] == 0,
        "causal_exact": xnor["causal_mask_nonzero_values"] == 0,
        "rows_normalized": xnor["attention_row_sum_max_error"] <= 1e-6,
        "relation_changes_state": audit["relation_standard_state_difference_fraction"] >= 0.05,
        "ownership_changes_state": audit["real_rolled_state_difference_fraction"] >= 0.20,
        "ownership_changes_register": audit["main_control_register_difference_fraction"] >= 0.20,
        "finite": audit["finite"],
        "budget": sum(v["objective_reads"] for v in register_training.values()) + relation_training["seen_next_tokens"] + clean_training["seen_next_tokens"] < 1_000_000,
        "deadline": time.perf_counter() - started <= G437.DEADLINE_SECONDS,
    }
    failures = [name for name, ok in direct_checks.items() if not ok]
    quality = evaluate(models, data, seq_len, device, started) if not failures else None
    passed = quality is not None and quality["quality_gate_pass"]
    result = {
        "verdict": "GLIM3_480P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT" if passed else ("GLIM3_480P_QUALITY_FAIL_CLOSE_RELATION_INVARIANCE" if quality is not None else "GLIM3_480P_NO_SCORE_STOP_RELATION_INVARIANCE"),
        "code_version": CODE_VERSION,
        "direct_gate_pass": not failures,
        "direct_gate_failures": failures,
        "relation_training": relation_training,
        "clean_training": clean_training,
        "register_training": register_training,
        "xnor": xnor,
        "activation": audit,
        "quality": quality,
        "resource": {"elapsed_seconds": time.perf_counter() - started, "objective_reads": sum(v["objective_reads"] for v in register_training.values()) + relation_training["seen_next_tokens"] + clean_training["seen_next_tokens"]},
        "asset_hashes": {"code": G437.sha256_file(Path(__file__)), "card": G437.sha256_file(CARD)},
        "claim_boundary": "same-origin dim64 screen; independent confirmation required before quality report",
    }
    G437.atomic_json(OUTPUT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    print("GLIM3_480P_SELF_TEST_PASS" if args.self_test else f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
