#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Learn a 512-bit Q/K feature mask for the causal successor-value attention."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_432P_CAUSAL_STATE_ATTENTION_QUALITY_GATE as G432
import GLIM3_486S_Q3_XNOR_OBSERVED_SUCCESSOR_CACHE_GATE as G486


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_487P_Q3_XNOR_자동특징선택_후속값주의_CARD.md"
OUTPUT = ROOT / "_glim3_487p_local" / "glim3_487p_results.json"
CODE_VERSION = "GLIM3_487P_Q3_XNOR_LEARNED_FEATURE_SUCCESSOR_ATTENTION_GATE_V1"
TRAIN_WINDOWS = 128
VAL_WINDOWS = 128
BATCH_SIZE = 8
EPOCHS = 4
LR = 0.02
MIX = 1.0 / 8.0
VAL_SEED = 487201
ORDER_SEED = 487101
BOOTSTRAP_SEED = 487701
BOOTSTRAP_REPS = 5000
DEADLINE_SECONDS = 600.0


class GateError(RuntimeError):
    pass


class HardMaskSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, shadow: torch.Tensor) -> torch.Tensor:
        return (shadow >= 0).to(shadow.dtype)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        return (gradient,)


class FeatureMask(nn.Module):
    def __init__(self, width: int = 512) -> None:
        super().__init__()
        self.shadow = nn.Parameter(torch.full((width,), 1e-3))

    def bits(self) -> torch.Tensor:
        return HardMaskSTE.apply(self.shadow)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def select_independent_starts(length: int) -> tuple[np.ndarray, dict[str, Any]]:
    prior = np.random.default_rng(G432.VAL_SEED).choice(
        length - G432.WINDOW_CHARS, size=G486.VAL_WINDOWS, replace=False
    ).astype(np.int64)
    candidates = np.random.default_rng(VAL_SEED).choice(
        length - G432.WINDOW_CHARS, size=4096, replace=False
    ).astype(np.int64)
    selected: list[int] = []
    for value in candidates.tolist():
        if np.min(np.abs(prior - value)) < G432.WINDOW_CHARS:
            continue
        if selected and np.min(np.abs(np.asarray(selected) - value)) < G432.WINDOW_CHARS:
            continue
        selected.append(value)
        if len(selected) == VAL_WINDOWS:
            break
    if len(selected) != VAL_WINDOWS:
        raise GateError("could not select independent validation windows")
    starts = np.asarray(selected, dtype=np.int64)
    return starts, {
        "prior_486_minimum_distance": int(np.min(np.abs(starts[:, None] - prior[None, :]))),
        "within_487_minimum_distance": int(np.min(np.abs(starts[:, None] - starts[None, :] + np.eye(len(starts), dtype=np.int64) * length))),
        "starts_sha256": hashlib.sha256(starts.tobytes()).hexdigest(),
    }


@torch.no_grad()
def cache_base_target_probability(
    states_i8: torch.Tensor,
    targets_i16: torch.Tensor,
    readout: G432.FrozenPM4Readout,
    device: torch.device,
    started: float,
) -> torch.Tensor:
    rows: list[torch.Tensor] = []
    for offset in range(0, len(states_i8), BATCH_SIZE):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise GateError("deadline exceeded while caching PM4 target probability")
        states = states_i8[offset : offset + BATCH_SIZE].to(device=device, dtype=torch.float32) / 8.0
        y = targets_i16[offset : offset + BATCH_SIZE].to(device=device, dtype=torch.long)
        probability = torch.softmax(readout.exact(states).float(), dim=-1)
        rows.append(probability.gather(-1, y.unsqueeze(-1)).squeeze(-1).cpu())
    return torch.cat(rows)


def attention_from_mask(state_int: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    length = state_int.size(1)
    masked = state_int.to(torch.float32) * mask.view(1, 1, -1)
    score = torch.matmul(masked, masked.transpose(1, 2)) / (64.0 * math.sqrt(state_int.size(-1)))
    allowed = torch.tril(torch.ones(length, length, dtype=torch.bool, device=state_int.device), diagonal=-1)
    attention = torch.softmax(score.masked_fill(~allowed, -1e4), dim=-1)
    attention = attention * (torch.arange(length, device=state_int.device) > 0).view(1, length, 1)
    return attention


def train_arm(
    states_i8: torch.Tensor,
    targets_i16: torch.Tensor,
    base_target_probability: torch.Tensor,
    control: bool,
    device: torch.device,
    started: float,
) -> tuple[FeatureMask, dict[str, Any]]:
    torch.manual_seed(487301)
    torch.cuda.manual_seed_all(487301)
    module = FeatureMask(states_i8.size(-1)).to(device)
    optimizer = torch.optim.AdamW(module.parameters(), lr=LR, weight_decay=0.0)
    rng = np.random.default_rng(ORDER_SEED)
    steps = 0
    gradient_nonzero = 0
    nonfinite_gradient = 0
    history: list[float] = []
    for _epoch in range(EPOCHS):
        order = rng.permutation(len(states_i8))
        total = 0.0
        batches = 0
        for offset in range(0, len(order), BATCH_SIZE):
            if time.perf_counter() - started > DEADLINE_SECONDS:
                raise GateError("deadline exceeded while training feature mask")
            indices = order[offset : offset + BATCH_SIZE]
            if len(indices) != BATCH_SIZE:
                continue
            state_int = states_i8[indices].to(device=device, dtype=torch.int64)
            y = targets_i16[indices].to(device=device, dtype=torch.long)
            base_p = base_target_probability[indices].to(device=device)
            values = torch.roll(y, shifts=1, dims=0) if control else y
            optimizer.zero_grad(set_to_none=True)
            attention = attention_from_mask(state_int, module.bits())
            match = y[:, :, None] == values[:, None, :]
            cache_target = (attention * match).sum(-1)
            probability = (1.0 - MIX) * base_p + MIX * cache_target
            probability[:, 0] = base_p[:, 0]
            loss = -torch.log(probability.clamp_min(torch.finfo(torch.float32).tiny)).mean()
            loss.backward()
            gradient = module.shadow.grad
            if gradient is None:
                raise GateError("missing mask gradient")
            gradient_nonzero += int(torch.count_nonzero(gradient) > 0)
            nonfinite_gradient += int(torch.count_nonzero(~torch.isfinite(gradient)))
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach())
            batches += 1
            steps += 1
        history.append(total / max(batches, 1))
    bits = module.bits().detach().cpu()
    return module, {
        "steps": steps,
        "seen_next_tokens": steps * BATCH_SIZE * G432.SEQ_LEN,
        "gradient_nonzero_steps": gradient_nonzero,
        "nonfinite_gradient_values": nonfinite_gradient,
        "active_fraction": float(bits.mean()),
        "flip_fraction_from_all_one": float((bits == 0).float().mean()),
        "history": history,
    }


@torch.no_grad()
def evaluate(
    states_i8: torch.Tensor,
    targets_i16: torch.Tensor,
    readout: G432.FrozenPM4Readout,
    main_mask: FeatureMask,
    control_mask: FeatureMask,
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    names = ("base", "identity", "main", "control")
    loss_rows = {name: [] for name in names}
    correct = {name: 0 for name in names}
    target_mass = {"main": 0.0, "control": 0.0}
    eligible = 0
    tokens = 0
    for offset in range(0, len(states_i8), BATCH_SIZE):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise GateError("deadline exceeded while evaluating")
        state_int = states_i8[offset : offset + BATCH_SIZE].to(device=device, dtype=torch.int64)
        y = targets_i16[offset : offset + BATCH_SIZE].to(device=device, dtype=torch.long)
        states = state_int.to(torch.float32) / 8.0
        logits = readout.exact(states)
        base_prob = torch.softmax(logits.float(), dim=-1)
        attention = {
            "identity": attention_from_mask(state_int, torch.ones(state_int.size(-1), device=device)),
            "main": attention_from_mask(state_int, main_mask.bits()),
            "control": attention_from_mask(state_int, control_mask.bits()),
        }
        values = {"identity": y, "main": y, "control": torch.roll(y, shifts=1, dims=0)}
        probabilities = {"base": base_prob}
        for name in ("identity", "main", "control"):
            cache = torch.zeros_like(base_prob)
            index = values[name][:, None, :].expand(len(y), y.size(1), y.size(1))
            cache.scatter_add_(2, index, attention[name])
            probability = (1.0 - MIX) * base_prob + MIX * cache
            probability[:, 0, :] = base_prob[:, 0, :]
            probabilities[name] = probability
        for name in names:
            p = probabilities[name].gather(-1, y.unsqueeze(-1)).squeeze(-1)
            loss = -torch.log(p.clamp_min(torch.finfo(torch.float32).tiny)) / math.log(2.0)
            loss_rows[name].extend(loss.mean(-1).cpu().tolist())
            correct[name] += int(torch.count_nonzero(probabilities[name].argmax(-1) == y))
        valid = (torch.arange(y.size(1), device=device) > 0).view(1, -1).expand(len(y), -1)
        for name in ("main", "control"):
            match = y[:, :, None] == values[name][:, None, :]
            mass = (attention[name] * match).sum(-1)
            target_mass[name] += float(mass.masked_select(valid).sum())
        eligible += int(valid.sum())
        tokens += int(y.numel())

    arrays = {name: np.asarray(values, dtype=np.float64) for name, values in loss_rows.items()}
    arms = {name: {"bpc": float(arrays[name].mean()), "accuracy": correct[name] / tokens} for name in names}
    comparisons: dict[str, Any] = {}
    for baseline, seed_add in (("base", 0), ("identity", 1), ("control", 2)):
        delta = arrays["main"] - arrays[baseline]
        rng = np.random.default_rng(BOOTSTRAP_SEED + seed_add)
        indices = rng.integers(0, len(delta), size=(BOOTSTRAP_REPS, len(delta)))
        boot = delta[indices].mean(1)
        wins = int(np.sum(delta < 0)); losses = int(np.sum(delta > 0))
        comparisons[baseline] = {
            "gain_bpc": arms[baseline]["bpc"] - arms["main"]["bpc"],
            "wins": wins, "losses": losses, "ties": int(len(delta) - wins - losses),
            "net_win_fraction": (wins - losses) / len(delta),
            "bootstrap_95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
        }
    return {
        "tokens": tokens,
        "arms": arms,
        "comparisons": comparisons,
        "main_target_attention_mass": target_mass["main"] / eligible,
        "control_target_attention_mass": target_mass["control"] / eligible,
        "target_attention_mass_gap": (target_mass["main"] - target_mass["control"]) / eligible,
    }


def run(self_test: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    if self_test:
        module = FeatureMask(4)
        bits = module.bits()
        (bits.sum()).backward()
        return {"verdict": "GLIM3_487P_SELF_TEST_PASS", "bits": bits.detach().tolist(), "gradient": module.shadow.grad.tolist()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise GateError("registered direct experiment requires CUDA")
    if G432.sha256_file(G432.CHECKPOINT) != G432.EXPECTED_CHECKPOINT or G432.sha256_file(G432.ARTIFACT) != G432.EXPECTED_ARTIFACT:
        raise GateError("base artifact hash mismatch")

    core = G432.import_file(G432.CORE_PATH, "glim3_487_core")
    core.DEVICE = device; core.SEQ_LEN = G432.SEQ_LEN; core.USE_AMP = False; core.USE_LAYER_CHECKPOINT = False
    g408 = G432.import_file(G432.G408_PATH, "glim3_487_g408")
    payload = torch.load(G432.CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    artifact = torch.load(G432.ARTIFACT, map_location="cpu", weights_only=False)
    model, probe = G432.build_model(core, payload, device)
    probe.load_state_dict(artifact["main_probe_state"], strict=True)
    readout = G432.FrozenPM4Readout(g408.compile_head(probe)).to(device).eval()
    data = G432.load_data(payload["char2idx"], TRAIN_WINDOWS, 1)
    val_starts, split_audit = select_independent_starts(len(data["val_ids"]))
    train_states, train_targets = G432.capture_states(model, data["train_ids"], data["train_starts"], device, started)
    train_base_p = cache_base_target_probability(train_states, train_targets, readout, device, started)
    main_mask, main_train = train_arm(train_states, train_targets, train_base_p, False, device, started)
    control_mask, control_train = train_arm(train_states, train_targets, train_base_p, True, device, started)
    val_states, val_targets = G432.capture_states(model, data["val_ids"], val_starts, device, started)
    xnor = G486.xnor_audit((val_states[:1].to(torch.int64) * main_mask.bits().detach().cpu().to(torch.int64)).to(torch.int8))
    quality = evaluate(val_states, val_targets, readout, main_mask, control_mask, device, started)
    main_bits = main_mask.bits().detach().cpu(); control_bits = control_mask.bits().detach().cpu()
    direct_gates = {
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "training_gradients_exact": main_train["gradient_nonzero_steps"] == main_train["steps"] and control_train["gradient_nonzero_steps"] == control_train["steps"] and main_train["nonfinite_gradient_values"] == 0 and control_train["nonfinite_gradient_values"] == 0,
        "main_mask_density_20_95pct": 0.20 <= main_train["active_fraction"] <= 0.95,
        "main_mask_flips_ge_5pct": main_train["flip_fraction_from_all_one"] >= 0.05,
        "main_control_mask_difference_ge_5pct": float((main_bits != control_bits).float().mean()) >= 0.05,
        "target_mass_gap_ge_002": quality["target_attention_mass_gap"] >= 0.02,
    }
    quality_gates = {
        "gain_over_base_ge_001": quality["comparisons"]["base"]["gain_bpc"] >= 0.01,
        "gain_over_control_ge_002": quality["comparisons"]["control"]["gain_bpc"] >= 0.02,
        "gain_over_identity_ge_0005": quality["comparisons"]["identity"]["gain_bpc"] >= 0.005,
        "accuracy_noninferior_all": quality["arms"]["main"]["accuracy"] >= max(quality["arms"][name]["accuracy"] for name in ("base", "identity", "control")),
        "base_window_net_ge_10pct": quality["comparisons"]["base"]["net_win_fraction"] >= 0.10,
        "identity_window_net_ge_10pct": quality["comparisons"]["identity"]["net_win_fraction"] >= 0.10,
        "base_bootstrap_upper_lt_zero": quality["comparisons"]["base"]["bootstrap_95"][1] < 0,
        "identity_bootstrap_upper_lt_zero": quality["comparisons"]["identity"]["bootstrap_95"][1] < 0,
    }
    result = {
        "verdict": "GLIM3_487P_QUALITY_PASS_INDEPENDENT_PACKED_AUDIT_REQUIRED" if all(direct_gates.values()) and all(quality_gates.values()) else "GLIM3_487P_FAIL_CLOSE_FEATURE_MASK",
        "code_version": CODE_VERSION,
        "device": torch.cuda.get_device_name(0),
        "elapsed_seconds": time.perf_counter() - started,
        "split_audit": split_audit,
        "training": {"main": main_train, "control": control_train, "main_control_mask_difference_fraction": float((main_bits != control_bits).float().mean())},
        "xnor": xnor,
        "quality": quality,
        "direct_gates": direct_gates,
        "quality_gates": quality_gates,
        "asset_hashes": {"code": G432.sha256_file(Path(__file__)), "card": G432.sha256_file(CARD), "checkpoint": G432.sha256_file(G432.CHECKPOINT), "pm4": G432.sha256_file(G432.ARTIFACT), "direct_486": G432.sha256_file(G486.OUTPUT)},
        "claim_boundary": "learned 512-bit Q/K feature selection with Q3/XNOR scores and causal observed successor values; independent packed end-to-end audit still required",
    }
    atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(); print(run(args.self_test)["verdict"])


if __name__ == "__main__":
    main()
