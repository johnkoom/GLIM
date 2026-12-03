#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 433P: one allowed structural repair of the 432P attention oracle."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
G432_PATH = ROOT / "GLIM3_432P_CAUSAL_STATE_ATTENTION_QUALITY_GATE.py"
CARD = ROOT / "GLIM3_433P_자동어텐션_전체어휘직접읽기_CARD.md"
OUTPUT = ROOT / "_glim3_433p_local" / "glim3_433p_results.json"
CODE_VERSION = "GLIM3_433P_CAUSAL_ATTENTION_FULL_VOCAB_GATE_V1"


def import_file(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


G432 = import_file(G432_PATH, "glim3_433_base_432")


class PastOnlyAttentionLogitResidual(nn.Module):
    def __init__(self, dim: int = 512, vocab_valid: int = 2560) -> None:
        super().__init__()
        self.query = nn.Linear(dim, G432.ATTN_DIM, bias=False)
        self.key = nn.Linear(dim, G432.ATTN_DIM, bias=False)
        self.value = nn.Linear(dim, G432.ATTN_DIM, bias=False)
        self.output = nn.Linear(G432.ATTN_DIM, vocab_valid, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(
        self, states: torch.Tensor, value_ownership_control: bool
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch, length, _ = states.shape
        query = self.query(states).view(
            batch, length, G432.HEADS, G432.HEAD_DIM
        ).transpose(1, 2)
        key = self.key(states).view(
            batch, length, G432.HEADS, G432.HEAD_DIM
        ).transpose(1, 2)
        value_source = torch.roll(states, shifts=1, dims=0) if value_ownership_control else states
        value = self.value(value_source).view(
            batch, length, G432.HEADS, G432.HEAD_DIM
        ).transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(G432.HEAD_DIM)
        # Past only: the diagonal and the future are hidden.  Position zero has
        # no causal past, so it receives a temporary finite row and is reset to
        # an exact zero context below.
        hidden = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=states.device), diagonal=0
        )
        scores = scores.masked_fill(hidden, float("-inf"))
        scores[:, :, 0, 0] = 0.0
        weights = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
        mixed = torch.matmul(weights, value)
        mixed[:, :, 0, :] = 0.0
        mixed = mixed.transpose(1, 2).reshape(batch, length, G432.ATTN_DIM)
        valid_delta = self.output(mixed)
        unknown = torch.zeros_like(valid_delta[..., :1])
        delta = torch.cat((unknown, valid_delta), dim=-1)
        return delta, {
            "weights_finite": torch.isfinite(weights).all(),
            "delta_finite": torch.isfinite(delta).all(),
        }


def parameter_vector(module: nn.Module) -> torch.Tensor:
    return torch.cat([parameter.detach().reshape(-1).cpu() for parameter in module.parameters()])


def train_arm(
    cached_states: torch.Tensor,
    cached_targets: torch.Tensor,
    readout: Any,
    control: bool,
    epochs: int,
    device: torch.device,
    started: float,
) -> tuple[PastOnlyAttentionLogitResidual, dict[str, Any]]:
    torch.manual_seed(G432.INIT_SEED)
    torch.cuda.manual_seed_all(G432.INIT_SEED)
    adapter = PastOnlyAttentionLogitResidual().to(device)
    initial = parameter_vector(adapter)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=G432.LR, weight_decay=0.01)
    rng = np.random.default_rng(G432.ORDER_SEED)
    history: list[dict[str, float]] = []
    steps = 0
    seen = 0
    for epoch in range(epochs):
        order = rng.permutation(len(cached_states))
        loss_sum = 0.0
        batches = 0
        for offset in range(0, len(order), G432.BATCH_SIZE):
            if time.perf_counter() - started > G432.DEADLINE_SECONDS:
                raise G432.GateError("deadline exceeded while training 433P")
            indices = order[offset : offset + G432.BATCH_SIZE]
            if len(indices) < 2:
                continue
            states = cached_states[indices].to(device=device, dtype=torch.float32) / 8.0
            targets = cached_targets[indices].to(device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            base_logits = readout.surrogate(states).detach()
            delta, diagnostics = adapter(states, control)
            logits = base_logits + delta
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            if (
                not torch.isfinite(loss)
                or not bool(diagnostics["weights_finite"])
                or not bool(diagnostics["delta_finite"])
            ):
                raise G432.GateError("nonfinite 433P training value")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach())
            batches += 1
            steps += 1
            seen += int(targets.numel())
        history.append({"epoch": epoch + 1, "mean_loss": loss_sum / max(batches, 1)})
    final = parameter_vector(adapter)
    return adapter, {
        "steps": steps,
        "seen_next_tokens": seen,
        "parameter_changed_fraction": float(torch.mean((final != initial).to(torch.float32))),
        "nonfinite_parameters": int(
            sum(torch.count_nonzero(~torch.isfinite(p)).item() for p in adapter.parameters())
        ),
        "history": history,
    }


@torch.no_grad()
def activation_audit(
    states_cpu: torch.Tensor,
    ordered: PastOnlyAttentionLogitResidual,
    control: PastOnlyAttentionLogitResidual,
    readout: Any,
    device: torch.device,
) -> dict[str, Any]:
    nonzero = 0
    total_delta = 0
    main_control_diff = 0
    main_base_diff = 0
    tokens = 0
    for offset in range(0, len(states_cpu), G432.BATCH_SIZE):
        states = states_cpu[offset : offset + G432.BATCH_SIZE].to(
            device=device, dtype=torch.float32
        ) / 8.0
        base = readout.exact(states)
        main_delta, _ = ordered(states, False)
        control_delta, _ = control(states, True)
        main = base + main_delta
        shuffled = base + control_delta
        nonzero += int(torch.count_nonzero(main_delta[..., 1:] != 0).item())
        total_delta += int(main_delta[..., 1:].numel())
        base_pred = base.argmax(dim=-1)
        main_pred = main.argmax(dim=-1)
        control_pred = shuffled.argmax(dim=-1)
        main_control_diff += int(torch.count_nonzero(main_pred != control_pred).item())
        main_base_diff += int(torch.count_nonzero(main_pred != base_pred).item())
        tokens += int(main_pred.numel())
    return {
        "ordered_delta_nonzero_fraction": nonzero / max(total_delta, 1),
        "ordered_control_argmax_difference_fraction": main_control_diff / max(tokens, 1),
        "ordered_base_argmax_difference_fraction": main_base_diff / max(tokens, 1),
        "tokens": tokens,
    }


@torch.no_grad()
def quality_score(
    states_cpu: torch.Tensor,
    targets_cpu: torch.Tensor,
    ordered: PastOnlyAttentionLogitResidual,
    control: PastOnlyAttentionLogitResidual,
    readout: Any,
    device: torch.device,
) -> dict[str, Any]:
    window_ce = {"base": [], "ordered": [], "control": []}
    correct = {"base": 0, "ordered": 0, "control": 0}
    tokens = 0
    for offset in range(0, len(states_cpu), G432.BATCH_SIZE):
        states = states_cpu[offset : offset + G432.BATCH_SIZE].to(
            device=device, dtype=torch.float32
        ) / 8.0
        targets = targets_cpu[offset : offset + G432.BATCH_SIZE].to(
            device=device, dtype=torch.long
        )
        base = readout.exact(states)
        ordered_delta, _ = ordered(states, False)
        control_delta, _ = control(states, True)
        logits_by_arm = {
            "base": base,
            "ordered": base + ordered_delta,
            "control": base + control_delta,
        }
        for name, logits in logits_by_arm.items():
            losses = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
            ).reshape(len(states), G432.SEQ_LEN)
            window_ce[name].extend(losses.mean(dim=1).cpu().tolist())
            correct[name] += int(torch.count_nonzero(logits.argmax(dim=-1) == targets).item())
        tokens += int(targets.numel())
    arrays = {
        name: np.asarray(values, dtype=np.float64) / math.log(2.0)
        for name, values in window_ce.items()
    }
    return {
        "tokens": tokens,
        "base": {"bpc": float(arrays["base"].mean()), "accuracy": correct["base"] / tokens},
        "ordered": {
            "bpc": float(arrays["ordered"].mean()),
            "accuracy": correct["ordered"] / tokens,
        },
        "control": {
            "bpc": float(arrays["control"].mean()),
            "accuracy": correct["control"] / tokens,
        },
        "ordered_minus_base": arrays["ordered"] - arrays["base"],
        "ordered_minus_control": arrays["ordered"] - arrays["control"],
    }


def run(self_test: bool) -> dict[str, Any]:
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise G432.GateError("433P requires CUDA")
    device = torch.device("cuda")
    if G432.sha256_file(G432.CHECKPOINT) != G432.EXPECTED_CHECKPOINT:
        raise G432.GateError("checkpoint hash mismatch")
    if G432.sha256_file(G432.ARTIFACT) != G432.EXPECTED_ARTIFACT:
        raise G432.GateError("PM4 artifact hash mismatch")
    core = G432.import_file(G432.CORE_PATH, "glim3_433_core")
    core.DEVICE = device
    core.SEQ_LEN = G432.SEQ_LEN
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    g408 = G432.import_file(G432.G408_PATH, "glim3_433_g408")
    payload = torch.load(
        G432.CHECKPOINT, map_location="cpu", weights_only=False, mmap=True
    )
    artifact = torch.load(G432.ARTIFACT, map_location="cpu", weights_only=False)
    model, probe = G432.build_model(core, payload, device)
    probe.load_state_dict(artifact["main_probe_state"], strict=True)
    readout = G432.FrozenPM4Readout(g408.compile_head(probe)).to(device).eval()
    train_windows = 4 if self_test else G432.TRAIN_WINDOWS
    val_windows = 4 if self_test else G432.VAL_WINDOWS
    epochs = 1 if self_test else G432.EPOCHS
    data = G432.load_data(payload["char2idx"], train_windows, val_windows)
    train_states, train_targets = G432.capture_states(
        model, data["train_ids"], data["train_starts"], device, started
    )
    val_states, val_targets = G432.capture_states(
        model, data["val_ids"], data["val_starts"], device, started
    )
    del model
    torch.cuda.empty_cache()
    ordered, ordered_train = train_arm(
        train_states, train_targets, readout, False, epochs, device, started
    )
    control, control_train = train_arm(
        train_states, train_targets, readout, True, epochs, device, started
    )
    activation = activation_audit(val_states, ordered, control, readout, device)
    activation_gates = {
        "ordered_delta_nonzero_ge_20pct": activation["ordered_delta_nonzero_fraction"] >= 0.20,
        "ordered_control_argmax_difference_ge_20pct": activation[
            "ordered_control_argmax_difference_fraction"
        ] >= 0.20,
        "ordered_base_argmax_difference_ge_20pct": activation[
            "ordered_base_argmax_difference_fraction"
        ] >= 0.20,
        "ordered_parameter_change_ge_1pct": ordered_train["parameter_changed_fraction"] >= 0.01,
        "control_parameter_change_ge_1pct": control_train["parameter_changed_fraction"] >= 0.01,
        "nonfinite_zero": ordered_train["nonfinite_parameters"] == control_train[
            "nonfinite_parameters"
        ] == 0,
    }
    quality: dict[str, Any] | None = None
    quality_gates: dict[str, bool] | None = None
    if self_test or all(activation_gates.values()):
        raw = quality_score(val_states, val_targets, ordered, control, readout, device)
        delta_base = raw.pop("ordered_minus_base")
        delta_control = raw.pop("ordered_minus_control")
        pair_base = G432.paired_summary(delta_base, 2)
        pair_control = G432.paired_summary(delta_control, 3)
        quality = {**raw, "ordered_vs_base": pair_base, "ordered_vs_control": pair_control}
        quality_gates = {
            "ordered_bpc_improves_base_ge_0_02": quality["base"]["bpc"] - quality[
                "ordered"
            ]["bpc"] >= 0.02,
            "ordered_bpc_improves_control_ge_0_02": quality["control"]["bpc"] - quality[
                "ordered"
            ]["bpc"] >= 0.02,
            "ordered_base_net_win_ge_20pct": pair_base["net_win_fraction"] >= 0.20,
            "ordered_control_net_win_ge_20pct": pair_control["net_win_fraction"] >= 0.20,
            "ordered_accuracy_nonregression": quality["ordered"]["accuracy"] >= quality[
                "base"
            ]["accuracy"],
            "ordered_base_bootstrap_upper_lt_zero": pair_base["bootstrap_95"][1] < 0,
            "ordered_control_bootstrap_upper_lt_zero": pair_control["bootstrap_95"][1] < 0,
        }
    elapsed = time.perf_counter() - started
    input_gates = {
        "checkpoint_and_artifact_exact": True,
        "checkpoint_complete_100m": payload.get("complete") is True
        and int(payload.get("data_m", -1)) == 100,
        "vocabulary_2561_unknown_zero": len(payload["char2idx"]) == 2561
        and payload["char2idx"].get("<UNK>") == 0,
        "oov_zero": data["audit"]["train_oov"] == data["audit"]["validation_oov"] == 0,
        "train_validation_overlap_zero": data["audit"]["train_validation_overlap"] == 0,
        "no_external_human_label_candidate": True,
        "budget_le_600_seconds": elapsed <= G432.DEADLINE_SECONDS,
    }
    if self_test:
        verdict = "GLIM3_433P_SELF_TEST_PASS" if quality is not None else "GLIM3_433P_SELF_TEST_FAIL"
    elif not all(input_gates.values()):
        verdict = "GLIM3_433P_INVALID"
    elif not all(activation_gates.values()):
        verdict = "GLIM3_433P_NO_SCORE_STOP"
    elif quality_gates is not None and all(quality_gates.values()):
        verdict = "GLIM3_433P_ATTENTION_LOGIT_ORACLE_QUALITY_PASS"
    else:
        verdict = "GLIM3_433P_ATTENTION_LOGIT_ORACLE_QUALITY_FAIL"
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
            "attention_float_oracle": True,
            "full_vocabulary_residual": True,
            "human_labels": False,
            "external_model_or_embedding": False,
            "candidate_set": False,
        },
        "data": data["audit"],
        "training": {"ordered": ordered_train, "value_ownership_control": control_train},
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
        "claim_boundary": (
            "frozen GLIM3 and PM4 plus float past-only attention full-vocabulary residual; "
            "no packed-XNOR attention or official score claim"
        ),
        "elapsed_seconds": elapsed,
    }
    G432.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_433P_ATTENTION_LOGIT_ORACLE_QUALITY_PASS":
        quality = result["quality"]
        print("품질 개선 성공")
        print(
            f"BPC {quality['base']['bpc']:.6f} -> {quality['ordered']['bpc']:.6f}, "
            f"accuracy {quality['base']['accuracy']:.6%} -> {quality['ordered']['accuracy']:.6%}"
        )
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
