#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mass-preserving learned +/- Q-to-K relation for causal successor attention."""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

import GLIM3_432P_CAUSAL_STATE_ATTENTION_QUALITY_GATE as G432
import GLIM3_486S_Q3_XNOR_OBSERVED_SUCCESSOR_CACHE_GATE as G486
import GLIM3_487P_Q3_XNOR_LEARNED_FEATURE_SUCCESSOR_ATTENTION_GATE as G487


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_488P_Q3_XNOR_질량보존_부호관계주의_CARD.md"
OUTPUT = ROOT / "_glim3_488p_local" / "glim3_488p_results.json"
CODE_VERSION = "GLIM3_488P_Q3_XNOR_MASS_PRESERVING_SIGN_RELATION_GATE_V1"
VAL_SEED = 488201
BOOTSTRAP_SEED = 488701
COEFFICIENTS = (1, 2, 4, 8, 16, -32)


class GateError(RuntimeError):
    pass


class HardSignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, shadow: torch.Tensor) -> torch.Tensor:
        return torch.where(shadow >= 0, torch.ones_like(shadow), -torch.ones_like(shadow))

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        return (gradient,)


class KeyParity(nn.Module):
    def __init__(self, width: int = 512) -> None:
        super().__init__()
        self.shadow = nn.Parameter(torch.full((width,), 1e-3))

    def signs(self) -> torch.Tensor:
        return HardSignSTE.apply(self.shadow)


def select_starts(length: int) -> tuple[np.ndarray, dict[str, Any]]:
    prior486 = np.random.default_rng(G432.VAL_SEED).choice(
        length - G432.WINDOW_CHARS, size=G486.VAL_WINDOWS, replace=False
    ).astype(np.int64)
    prior487, _ = G487.select_independent_starts(length)
    prior = np.concatenate((prior486, prior487))
    candidates = np.random.default_rng(VAL_SEED).choice(
        length - G432.WINDOW_CHARS, size=8192, replace=False
    ).astype(np.int64)
    selected: list[int] = []
    for value in candidates.tolist():
        if np.min(np.abs(prior - value)) < G432.WINDOW_CHARS:
            continue
        if selected and np.min(np.abs(np.asarray(selected) - value)) < G432.WINDOW_CHARS:
            continue
        selected.append(value)
        if len(selected) == G487.VAL_WINDOWS:
            break
    if len(selected) != G487.VAL_WINDOWS:
        raise GateError("could not select independent evaluation windows")
    starts = np.asarray(selected, dtype=np.int64)
    offdiag = np.abs(starts[:, None] - starts[None, :]).astype(np.float64)
    np.fill_diagonal(offdiag, np.inf)
    return starts, {
        "prior_minimum_distance": int(np.min(np.abs(starts[:, None] - prior[None, :]))),
        "within_minimum_distance": int(np.min(offdiag)),
        "starts_sha256": hashlib.sha256(starts.tobytes()).hexdigest(),
    }


def key_words(state_int: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    return (state_int.to(torch.float32) * signs.view(1, 1, -1)).clamp(-32, 31)


def attention(state_int: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    length = state_int.size(1)
    query = state_int.to(torch.float32)
    key = key_words(state_int, signs)
    score = torch.matmul(query, key.transpose(1, 2)) / (64.0 * math.sqrt(state_int.size(-1)))
    allowed = torch.tril(torch.ones(length, length, dtype=torch.bool, device=state_int.device), diagonal=-1)
    weights = torch.softmax(score.masked_fill(~allowed, -1e4), dim=-1)
    return weights * (torch.arange(length, device=state_int.device) > 0).view(1, length, 1)


@torch.no_grad()
def xnor_audit(query_words: torch.Tensor, key_words_: torch.Tensor) -> dict[str, Any]:
    query = query_words[0].to(torch.int64)
    key = key_words_[0].to(torch.int64)
    q_unsigned = query & 63; k_unsigned = key & 63
    q_bits = torch.stack([(q_unsigned >> shift) & 1 for shift in range(6)], dim=-1)
    k_bits = torch.stack([(k_unsigned >> shift) & 1 for shift in range(6)], dim=-1)
    direct = query @ key.transpose(0, 1)
    weighted = torch.zeros_like(direct)
    for i, ci in enumerate(COEFFICIENTS):
        for j, cj in enumerate(COEFFICIENTS):
            matches = (q_bits[..., i][:, None, :] == k_bits[..., j][None, :, :]).sum(-1).to(torch.int64)
            weighted.add_(ci * cj * matches)
    rebuilt = (weighted - query.size(-1) - query.sum(-1)[:, None] - key.sum(-1)[None, :]) // 2
    return {"tested_scores": int(direct.numel()), "q3_dot_xnor_mismatches": int(torch.count_nonzero(direct != rebuilt)), "plane_pairs_per_score": 36}


def train_arm(
    states_i8: torch.Tensor,
    targets_i16: torch.Tensor,
    base_target_probability: torch.Tensor,
    control: bool,
    device: torch.device,
    started: float,
) -> tuple[KeyParity, dict[str, Any]]:
    torch.manual_seed(488301); torch.cuda.manual_seed_all(488301)
    module = KeyParity(states_i8.size(-1)).to(device)
    optimizer = torch.optim.AdamW(module.parameters(), lr=G487.LR, weight_decay=0.0)
    rng = np.random.default_rng(G487.ORDER_SEED)
    steps = 0; grad_steps = 0; nonfinite = 0; history: list[float] = []
    for _epoch in range(G487.EPOCHS):
        order = rng.permutation(len(states_i8)); total = 0.0; batches = 0
        for offset in range(0, len(order), G487.BATCH_SIZE):
            if time.perf_counter() - started > G487.DEADLINE_SECONDS:
                raise GateError("deadline exceeded while training parity")
            indices = order[offset : offset + G487.BATCH_SIZE]
            if len(indices) != G487.BATCH_SIZE:
                continue
            state_int = states_i8[indices].to(device=device, dtype=torch.int64)
            y = targets_i16[indices].to(device=device, dtype=torch.long)
            base_p = base_target_probability[indices].to(device=device)
            values = torch.roll(y, shifts=1, dims=0) if control else y
            optimizer.zero_grad(set_to_none=True)
            weights = attention(state_int, module.signs())
            target_mass = (weights * (y[:, :, None] == values[:, None, :])).sum(-1)
            probability = (1.0 - G487.MIX) * base_p + G487.MIX * target_mass
            probability = torch.cat((base_p[:, :1], probability[:, 1:]), dim=1)
            loss = -torch.log(probability.clamp_min(torch.finfo(torch.float32).tiny)).mean()
            loss.backward()
            gradient = module.shadow.grad
            if gradient is None:
                raise GateError("missing parity gradient")
            grad_steps += int(torch.count_nonzero(gradient) > 0)
            nonfinite += int(torch.count_nonzero(~torch.isfinite(gradient)))
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
            optimizer.step(); total += float(loss.detach()); batches += 1; steps += 1
        history.append(total / max(batches, 1))
    signs = module.signs().detach().cpu()
    return module, {
        "steps": steps,
        "seen_next_tokens": steps * G487.BATCH_SIZE * G432.SEQ_LEN,
        "gradient_nonzero_steps": grad_steps,
        "nonfinite_gradient_values": nonfinite,
        "negative_fraction": float((signs < 0).float().mean()),
        "history": history,
    }


@torch.no_grad()
def evaluate(
    states_i8: torch.Tensor,
    targets_i16: torch.Tensor,
    readout: G432.FrozenPM4Readout,
    main: KeyParity,
    control: KeyParity,
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    names = ("base", "identity", "main", "control")
    rows = {name: [] for name in names}; correct = {name: 0 for name in names}
    mass = {"main": 0.0, "control": 0.0}; eligible = 0; tokens = 0
    for offset in range(0, len(states_i8), G487.BATCH_SIZE):
        if time.perf_counter() - started > G487.DEADLINE_SECONDS:
            raise GateError("deadline exceeded while evaluating")
        state_int = states_i8[offset : offset + G487.BATCH_SIZE].to(device=device, dtype=torch.int64)
        y = targets_i16[offset : offset + G487.BATCH_SIZE].to(device=device, dtype=torch.long)
        logits = readout.exact(state_int.to(torch.float32) / 8.0)
        base = torch.softmax(logits.float(), dim=-1)
        weights = {
            "identity": attention(state_int, torch.ones(state_int.size(-1), device=device)),
            "main": attention(state_int, main.signs()),
            "control": attention(state_int, control.signs()),
        }
        values = {"identity": y, "main": y, "control": torch.roll(y, shifts=1, dims=0)}
        probs = {"base": base}
        for name in ("identity", "main", "control"):
            cache = torch.zeros_like(base)
            cache.scatter_add_(2, values[name][:, None, :].expand(len(y), y.size(1), y.size(1)), weights[name])
            p = (1.0 - G487.MIX) * base + G487.MIX * cache
            p[:, 0, :] = base[:, 0, :]
            probs[name] = p
        for name in names:
            target_p = probs[name].gather(-1, y.unsqueeze(-1)).squeeze(-1)
            loss = -torch.log(target_p.clamp_min(torch.finfo(torch.float32).tiny)) / math.log(2.0)
            rows[name].extend(loss.mean(-1).cpu().tolist())
            correct[name] += int(torch.count_nonzero(probs[name].argmax(-1) == y))
        valid = (torch.arange(y.size(1), device=device) > 0).view(1, -1).expand(len(y), -1)
        for name in ("main", "control"):
            target_mass = (weights[name] * (y[:, :, None] == values[name][:, None, :])).sum(-1)
            mass[name] += float(target_mass.masked_select(valid).sum())
        eligible += int(valid.sum()); tokens += int(y.numel())
    arrays = {name: np.asarray(value, dtype=np.float64) for name, value in rows.items()}
    arms = {name: {"bpc": float(arrays[name].mean()), "accuracy": correct[name] / tokens} for name in names}
    comparisons: dict[str, Any] = {}
    for baseline, add in (("base", 0), ("identity", 1), ("control", 2)):
        delta = arrays["main"] - arrays[baseline]
        rng = np.random.default_rng(BOOTSTRAP_SEED + add)
        indices = rng.integers(0, len(delta), size=(G487.BOOTSTRAP_REPS, len(delta)))
        boot = delta[indices].mean(1); wins = int(np.sum(delta < 0)); losses = int(np.sum(delta > 0))
        comparisons[baseline] = {
            "gain_bpc": arms[baseline]["bpc"] - arms["main"]["bpc"],
            "wins": wins, "losses": losses, "ties": int(len(delta)-wins-losses),
            "net_win_fraction": (wins-losses)/len(delta),
            "bootstrap_95": [float(np.quantile(boot,.025)), float(np.quantile(boot,.975))],
        }
    return {"tokens": tokens, "arms": arms, "comparisons": comparisons, "main_target_attention_mass": mass["main"]/eligible, "control_target_attention_mass": mass["control"]/eligible, "target_attention_mass_gap": (mass["main"]-mass["control"])/eligible}


def run(self_test: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    if self_test:
        module = KeyParity(4); signs = module.signs(); signs.sum().backward()
        return {"verdict": "GLIM3_488P_SELF_TEST_PASS", "signs": signs.detach().tolist(), "gradient": module.shadow.grad.tolist()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda": raise GateError("registered experiment requires CUDA")
    if G432.sha256_file(G432.CHECKPOINT) != G432.EXPECTED_CHECKPOINT or G432.sha256_file(G432.ARTIFACT) != G432.EXPECTED_ARTIFACT: raise GateError("artifact hash mismatch")
    core = G432.import_file(G432.CORE_PATH, "glim3_488_core"); core.DEVICE=device; core.SEQ_LEN=G432.SEQ_LEN; core.USE_AMP=False; core.USE_LAYER_CHECKPOINT=False
    g408 = G432.import_file(G432.G408_PATH, "glim3_488_g408")
    payload = torch.load(G432.CHECKPOINT, map_location="cpu", weights_only=False, mmap=True); artifact = torch.load(G432.ARTIFACT, map_location="cpu", weights_only=False)
    model, probe = G432.build_model(core, payload, device); probe.load_state_dict(artifact["main_probe_state"], strict=True)
    readout = G432.FrozenPM4Readout(g408.compile_head(probe)).to(device).eval()
    data = G432.load_data(payload["char2idx"], G487.TRAIN_WINDOWS, 1); val_starts, split = select_starts(len(data["val_ids"]))
    train_states, train_targets = G432.capture_states(model, data["train_ids"], data["train_starts"], device, started)
    base_p = G487.cache_base_target_probability(train_states, train_targets, readout, device, started)
    main, main_train = train_arm(train_states, train_targets, base_p, False, device, started)
    control, control_train = train_arm(train_states, train_targets, base_p, True, device, started)
    val_states, val_targets = G432.capture_states(model, data["val_ids"], val_starts, device, started)
    main_signs = main.signs().detach(); control_signs = control.signs().detach()
    query = val_states[:1].to(device=device, dtype=torch.int64); keys = key_words(query, main_signs).round().to(torch.int64)
    xnor = xnor_audit(query.cpu(), keys.cpu()); quality = evaluate(val_states, val_targets, readout, main, control, device, started)
    sign_difference = float((main_signs != control_signs).float().mean())
    direct = {
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "gradients_nonzero_finite": main_train["gradient_nonzero_steps"] == main_train["steps"] and control_train["gradient_nonzero_steps"] == control_train["steps"] and main_train["nonfinite_gradient_values"] == 0 and control_train["nonfinite_gradient_values"] == 0,
        "main_negative_fraction_10_90pct": 0.10 <= main_train["negative_fraction"] <= 0.90,
        "main_control_sign_difference_ge_5pct": sign_difference >= 0.05,
        "target_mass_gap_ge_002": quality["target_attention_mass_gap"] >= 0.02,
    }
    qgate = {
        "gain_over_base_ge_001": quality["comparisons"]["base"]["gain_bpc"] >= 0.01,
        "gain_over_control_ge_002": quality["comparisons"]["control"]["gain_bpc"] >= 0.02,
        "gain_over_identity_ge_0005": quality["comparisons"]["identity"]["gain_bpc"] >= 0.005,
        "accuracy_noninferior_all": quality["arms"]["main"]["accuracy"] >= max(quality["arms"][name]["accuracy"] for name in ("base","identity","control")),
        "base_window_net_ge_10pct": quality["comparisons"]["base"]["net_win_fraction"] >= 0.10,
        "identity_window_net_ge_10pct": quality["comparisons"]["identity"]["net_win_fraction"] >= 0.10,
        "base_bootstrap_upper_lt_zero": quality["comparisons"]["base"]["bootstrap_95"][1] < 0,
        "identity_bootstrap_upper_lt_zero": quality["comparisons"]["identity"]["bootstrap_95"][1] < 0,
    }
    result = {
        "verdict": "GLIM3_488P_QUALITY_PASS_INDEPENDENT_PACKED_AUDIT_REQUIRED" if all(direct.values()) and all(qgate.values()) else "GLIM3_488P_FAIL_CLOSE_SIGN_RELATION",
        "code_version": CODE_VERSION, "device": torch.cuda.get_device_name(0), "elapsed_seconds": time.perf_counter()-started,
        "split_audit": split, "training": {"main": main_train, "control": control_train, "main_control_sign_difference_fraction": sign_difference},
        "learned_relation": {
            "main_signs": main_signs.to(torch.int8).cpu().tolist(),
            "control_signs": control_signs.to(torch.int8).cpu().tolist(),
            "main_signs_sha256": hashlib.sha256(main_signs.to(torch.int8).cpu().numpy().tobytes()).hexdigest(),
            "control_signs_sha256": hashlib.sha256(control_signs.to(torch.int8).cpu().numpy().tobytes()).hexdigest(),
        },
        "xnor": xnor, "quality": quality, "direct_gates": direct, "quality_gates": qgate,
        "asset_hashes": {"code": G432.sha256_file(Path(__file__)), "card": G432.sha256_file(CARD), "checkpoint": G432.sha256_file(G432.CHECKPOINT), "pm4": G432.sha256_file(G432.ARTIFACT)},
        "claim_boundary": "mass-preserving learned +/- Q-to-K relation; independent packed end-to-end audit required",
    }
    G487.atomic_json(OUTPUT, result); return result


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--self-test", action="store_true"); args=parser.parse_args(); print(run(args.self_test)["verdict"])


if __name__ == "__main__": main()
