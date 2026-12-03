#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 435P: BiBERT-style bool/XNOR causal multi-attention gate."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_433P_CAUSAL_ATTENTION_FULL_VOCAB_GATE as G433


G432 = G433.G432
ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_435P_BIBERT식_XNOR_다중주의집중_CARD.md"
OUTPUT = ROOT / "_glim3_435p_local" / "glim3_435p_results.json"
CODE_VERSION = "GLIM3_435P_BIBERT_XNOR_MULTI_ATTENTION_GATE_V1"


class SignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, value: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(value)
        return torch.where(value >= 0, torch.ones_like(value), -torch.ones_like(value))

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        (value,) = ctx.saved_tensors
        return (gradient * (value.abs() <= 1).to(gradient.dtype),)


class BoolSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, value: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(value)
        return (value >= 0).to(value.dtype)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        (value,) = ctx.saved_tensors
        return (gradient * (value.abs() <= 1).to(gradient.dtype),)


def sign_ste(value: torch.Tensor) -> torch.Tensor:
    return SignSTE.apply(value)


def bool_ste(value: torch.Tensor) -> torch.Tensor:
    return BoolSTE.apply(value)


class BinaryMultiAttentionLogitResidual(nn.Module):
    def __init__(self, dim: int = 512, vocab_valid: int = 2560) -> None:
        super().__init__()
        width = G432.ATTN_DIM
        self.query_shadow = nn.Parameter(torch.empty(width, dim))
        self.key_shadow = nn.Parameter(torch.empty(width, dim))
        self.value_shadow = nn.Parameter(torch.empty(width, dim))
        self.output_shadow = nn.Parameter(torch.zeros(vocab_valid, width))
        nn.init.normal_(self.query_shadow, mean=0.0, std=0.02)
        nn.init.normal_(self.key_shadow, mean=0.0, std=0.02)
        nn.init.normal_(self.value_shadow, mean=0.0, std=0.02)

    @staticmethod
    def _project(states: torch.Tensor, shadow: torch.Tensor) -> torch.Tensor:
        return sign_ste(F.linear(G432.q3(states), sign_ste(shadow)))

    def binary_qkv(
        self, states: torch.Tensor, value_source: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, length, _ = states.shape
        shape = (batch, length, G432.HEADS, G432.HEAD_DIM)
        query = self._project(states, self.query_shadow).view(shape).transpose(1, 2)
        key = self._project(states, self.key_shadow).view(shape).transpose(1, 2)
        value = self._project(value_source, self.value_shadow).view(shape).transpose(1, 2)
        return query, key, value

    def forward(
        self, states: torch.Tensor, value_ownership_control: bool
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch, length, _ = states.shape
        value_source = torch.roll(states, shifts=1, dims=0) if value_ownership_control else states
        query, key, value = self.binary_qkv(states, value_source)
        score = torch.matmul(query, key.transpose(-2, -1)) / G432.HEAD_DIM
        relation = bool_ste(score)
        causal = torch.tril(
            torch.ones(length, length, dtype=relation.dtype, device=states.device), diagonal=-1
        )
        relation = relation * causal
        count = relation.sum(dim=-1, keepdim=True)
        summed = torch.matmul(relation, value)
        mixed = torch.where(count > 0, sign_ste(summed), torch.zeros_like(summed))
        mixed = mixed.transpose(1, 2).reshape(batch, length, G432.ATTN_DIM)
        output_q3 = G432.q3(self.output_shadow)
        valid_delta = F.linear(mixed, output_q3) / G432.ATTN_DIM
        unknown = torch.zeros_like(valid_delta[..., :1])
        delta = torch.cat((unknown, valid_delta), dim=-1)
        eligible = causal.sum() * batch * G432.HEADS
        return delta, {
            "weights_finite": torch.isfinite(relation).all(),
            "delta_finite": torch.isfinite(delta).all(),
            "relation_density": relation.sum() / eligible.clamp_min(1),
            "selected_count_mean": count.mean(),
        }


def signs(module: BinaryMultiAttentionLogitResidual) -> dict[str, torch.Tensor]:
    return {
        "query": (module.query_shadow.detach() >= 0).cpu(),
        "key": (module.key_shadow.detach() >= 0).cpu(),
        "value": (module.value_shadow.detach() >= 0).cpu(),
    }


def train_arm(
    cached_states: torch.Tensor,
    cached_targets: torch.Tensor,
    readout: Any,
    control: bool,
    epochs: int,
    device: torch.device,
    started: float,
) -> tuple[BinaryMultiAttentionLogitResidual, dict[str, Any]]:
    torch.manual_seed(G432.INIT_SEED)
    torch.cuda.manual_seed_all(G432.INIT_SEED)
    adapter = BinaryMultiAttentionLogitResidual().to(device)
    initial = G433.parameter_vector(adapter)
    initial_signs = signs(adapter)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=G432.LR, weight_decay=0.01)
    rng = np.random.default_rng(G432.ORDER_SEED)
    history: list[dict[str, float]] = []
    steps = seen = 0
    for epoch in range(epochs):
        order = rng.permutation(len(cached_states))
        loss_sum = density_sum = 0.0
        batches = 0
        for offset in range(0, len(order), G432.BATCH_SIZE):
            if time.perf_counter() - started > G432.DEADLINE_SECONDS:
                raise G432.GateError("deadline exceeded while training 435P")
            indices = order[offset : offset + G432.BATCH_SIZE]
            if len(indices) < 2:
                continue
            states = cached_states[indices].to(device=device, dtype=torch.float32) / 8.0
            targets = cached_targets[indices].to(device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            base = readout.surrogate(states).detach()
            delta, diagnostics = adapter(states, control)
            loss = F.cross_entropy((base + delta).reshape(-1, 2561), targets.reshape(-1))
            if not torch.isfinite(loss) or not bool(diagnostics["weights_finite"]) or not bool(diagnostics["delta_finite"]):
                raise G432.GateError("nonfinite 435P training value")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                adapter.query_shadow.clamp_(-1, 1)
                adapter.key_shadow.clamp_(-1, 1)
                adapter.value_shadow.clamp_(-1, 1)
                adapter.output_shadow.clamp_(-4, 3.875)
            loss_sum += float(loss.detach())
            density_sum += float(diagnostics["relation_density"].detach())
            batches += 1
            steps += 1
            seen += int(targets.numel())
        history.append({
            "epoch": epoch + 1,
            "mean_loss": loss_sum / max(batches, 1),
            "mean_relation_density": density_sum / max(batches, 1),
        })
    final = G433.parameter_vector(adapter)
    final_signs = signs(adapter)
    return adapter, {
        "steps": steps,
        "seen_next_tokens": seen,
        "parameter_changed_fraction": float(torch.mean((final != initial).float())),
        "sign_flip_fraction": {
            name: float(torch.mean((final_signs[name] != initial_signs[name]).float()))
            for name in initial_signs
        },
        "nonfinite_parameters": int(sum(torch.count_nonzero(~torch.isfinite(p)).item() for p in adapter.parameters())),
        "history": history,
    }


@torch.no_grad()
def logical_xnor_audit(
    adapter: BinaryMultiAttentionLogitResidual,
    states_cpu: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    states = states_cpu[:2].to(device=device, dtype=torch.float32) / 8.0
    query, key, _ = adapter.binary_qkv(states, states)
    dot = torch.matmul(query, key.transpose(-2, -1)).round().to(torch.int64)
    matches = (query.unsqueeze(-2) == key.unsqueeze(-3)).sum(dim=-1).to(torch.int64)
    rebuilt = 2 * matches - G432.HEAD_DIM
    return {
        "qk_dot_xnor_mismatches": int(torch.count_nonzero(dot != rebuilt).item()),
        "tested_scores": int(dot.numel()),
        "actual_packed_xnor_popcount": False,
        "logical_xnor_eligible": True,
    }


@torch.no_grad()
def activation_audit(
    states_cpu: torch.Tensor,
    ordered: BinaryMultiAttentionLogitResidual,
    control: BinaryMultiAttentionLogitResidual,
    readout: Any,
    device: torch.device,
) -> dict[str, Any]:
    base_audit = G433.activation_audit(states_cpu, ordered, control, readout, device)
    density_sum = selected_sum = 0.0
    batches = 0
    for offset in range(0, len(states_cpu), G432.BATCH_SIZE):
        states = states_cpu[offset : offset + G432.BATCH_SIZE].to(device=device, dtype=torch.float32) / 8.0
        _, diagnostics = ordered(states, False)
        density_sum += float(diagnostics["relation_density"])
        selected_sum += float(diagnostics["selected_count_mean"])
        batches += 1
    return {
        **base_audit,
        "ordered_relation_density": density_sum / max(batches, 1),
        "ordered_selected_count_mean": selected_sum / max(batches, 1),
    }


def run(self_test: bool) -> dict[str, Any]:
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise G432.GateError("435P requires CUDA")
    device = torch.device("cuda")
    if G432.sha256_file(G432.CHECKPOINT) != G432.EXPECTED_CHECKPOINT:
        raise G432.GateError("checkpoint hash mismatch")
    if G432.sha256_file(G432.ARTIFACT) != G432.EXPECTED_ARTIFACT:
        raise G432.GateError("PM4 artifact hash mismatch")
    core = G432.import_file(G432.CORE_PATH, "glim3_435_core")
    core.DEVICE = device
    core.SEQ_LEN = G432.SEQ_LEN
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    g408 = G432.import_file(G432.G408_PATH, "glim3_435_g408")
    payload = torch.load(G432.CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    artifact = torch.load(G432.ARTIFACT, map_location="cpu", weights_only=False)
    model, probe = G432.build_model(core, payload, device)
    probe.load_state_dict(artifact["main_probe_state"], strict=True)
    readout = G432.FrozenPM4Readout(g408.compile_head(probe)).to(device).eval()
    train_windows = 4 if self_test else G432.TRAIN_WINDOWS
    val_windows = 4 if self_test else G432.VAL_WINDOWS
    epochs = 1 if self_test else G432.EPOCHS
    data = G432.load_data(payload["char2idx"], train_windows, val_windows)
    train_states, train_targets = G432.capture_states(model, data["train_ids"], data["train_starts"], device, started)
    val_states, val_targets = G432.capture_states(model, data["val_ids"], data["val_starts"], device, started)
    del model
    torch.cuda.empty_cache()
    ordered, ordered_train = train_arm(train_states, train_targets, readout, False, epochs, device, started)
    control, control_train = train_arm(train_states, train_targets, readout, True, epochs, device, started)
    xnor_audit = logical_xnor_audit(ordered, val_states, device)
    activation = activation_audit(val_states, ordered, control, readout, device)
    activation_gates = {
        "qk_xnor_exact": xnor_audit["qk_dot_xnor_mismatches"] == 0,
        "relation_density_ge_1pct": activation["ordered_relation_density"] >= 0.01,
        "relation_density_le_80pct": activation["ordered_relation_density"] <= 0.80,
        "ordered_delta_nonzero_ge_20pct": activation["ordered_delta_nonzero_fraction"] >= 0.20,
        "ordered_control_argmax_difference_ge_20pct": activation["ordered_control_argmax_difference_fraction"] >= 0.20,
        "ordered_base_argmax_difference_ge_20pct": activation["ordered_base_argmax_difference_fraction"] >= 0.20,
        "ordered_parameter_change_ge_1pct": ordered_train["parameter_changed_fraction"] >= 0.01,
        "control_parameter_change_ge_1pct": control_train["parameter_changed_fraction"] >= 0.01,
        "nonfinite_zero": ordered_train["nonfinite_parameters"] == control_train["nonfinite_parameters"] == 0,
    }
    quality = quality_gates = None
    if self_test or all(activation_gates.values()):
        raw = G433.quality_score(val_states, val_targets, ordered, control, readout, device)
        delta_base = raw.pop("ordered_minus_base")
        delta_control = raw.pop("ordered_minus_control")
        pair_base = G432.paired_summary(delta_base, 4)
        pair_control = G432.paired_summary(delta_control, 5)
        quality = {**raw, "ordered_vs_base": pair_base, "ordered_vs_control": pair_control}
        quality_gates = {
            "ordered_bpc_improves_base_ge_0_02": quality["base"]["bpc"] - quality["ordered"]["bpc"] >= 0.02,
            "ordered_bpc_improves_control_ge_0_02": quality["control"]["bpc"] - quality["ordered"]["bpc"] >= 0.02,
            "ordered_base_net_win_ge_20pct": pair_base["net_win_fraction"] >= 0.20,
            "ordered_control_net_win_ge_20pct": pair_control["net_win_fraction"] >= 0.20,
            "ordered_accuracy_nonregression": quality["ordered"]["accuracy"] >= quality["base"]["accuracy"],
            "ordered_base_bootstrap_upper_lt_zero": pair_base["bootstrap_95"][1] < 0,
            "ordered_control_bootstrap_upper_lt_zero": pair_control["bootstrap_95"][1] < 0,
        }
    elapsed = time.perf_counter() - started
    input_gates = {
        "checkpoint_and_artifact_exact": True,
        "checkpoint_complete_100m": payload.get("complete") is True and int(payload.get("data_m", -1)) == 100,
        "vocabulary_2561_unknown_zero": len(payload["char2idx"]) == 2561 and payload["char2idx"].get("<UNK>") == 0,
        "oov_zero": data["audit"]["train_oov"] == data["audit"]["validation_oov"] == 0,
        "train_validation_overlap_zero": data["audit"]["train_validation_overlap"] == 0,
        "external_teacher_distillation_human_labels_candidates_zero": True,
        "budget_le_600_seconds": elapsed <= G432.DEADLINE_SECONDS,
    }
    if self_test:
        verdict = "GLIM3_435P_SELF_TEST_PASS" if quality is not None else "GLIM3_435P_SELF_TEST_FAIL"
    elif not all(input_gates.values()):
        verdict = "GLIM3_435P_INVALID"
    elif not all(activation_gates.values()):
        verdict = "GLIM3_435P_NO_SCORE_STOP"
    elif quality_gates is not None and all(quality_gates.values()):
        verdict = "GLIM3_435P_BIBERT_XNOR_ATTENTION_QUALITY_PASS"
    else:
        verdict = "GLIM3_435P_BIBERT_XNOR_ATTENTION_QUALITY_FAIL"
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "device": torch.cuda.get_device_name(0),
        "configuration": {
            "sequence_length": G432.SEQ_LEN,
            "train_windows": train_windows,
            "validation_windows": val_windows,
            "epochs": epochs,
            "batch_size": G432.BATCH_SIZE,
            "heads": G432.HEADS,
            "head_dim": G432.HEAD_DIM,
            "learning_rate": G432.LR,
            "past_only": True,
            "body_frozen": True,
            "pm4_readout_frozen": True,
            "qkv_binary": True,
            "attention_mask_binary_01": True,
            "value_majority_binary": True,
            "softmax": False,
            "output_weight_q3": True,
            "actual_packed_attention": False,
            "external_teacher_or_distillation": False,
            "human_labels": False,
            "candidate_set": False,
        },
        "data": data["audit"],
        "training": {"ordered": ordered_train, "value_ownership_control": control_train},
        "xnor_audit": xnor_audit,
        "activation": activation,
        "input_gates": input_gates,
        "activation_gates": activation_gates,
        "quality": quality,
        "quality_gates": quality_gates,
        "asset_hashes": {
            "code": G432.sha256_file(Path(__file__)),
            "card": G432.sha256_file(CARD),
            "checkpoint": G432.sha256_file(G432.CHECKPOINT),
            "pm4_artifact": G432.sha256_file(G432.ARTIFACT),
        },
        "official_score_before": {"learning": 58, "inference": 66, "output": 38},
        "official_score_after": {"learning": 58, "inference": 66, "output": 38},
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "claim_boundary": "BiBERT-style logical binary attention core; no packed-speed or official-score claim",
        "elapsed_seconds": elapsed,
    }
    G432.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_435P_BIBERT_XNOR_ATTENTION_QUALITY_PASS":
        quality = result["quality"]
        print("이진 다중주의집중 품질 개선 성공")
        print(f"BPC {quality['base']['bpc']:.6f} -> {quality['ordered']['bpc']:.6f}, accuracy {quality['base']['accuracy']:.6%} -> {quality['ordered']['accuracy']:.6%}")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
