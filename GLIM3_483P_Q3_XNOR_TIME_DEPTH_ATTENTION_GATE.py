#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 483P: Q3/XNOR causal attention over time and all six GLIM layers."""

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
import torch.nn.functional as F

import GLIM3_432P_CAUSAL_STATE_ATTENTION_QUALITY_GATE as G432


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_483P_Q3_XNOR_시간깊이주의_CARD.md"
OUTPUT = ROOT / "_glim3_483p_local" / "glim3_483p_results.json"
CODE_VERSION = "GLIM3_483P_Q3_XNOR_TIME_DEPTH_ATTENTION_GATE_V1"

SEQ_LEN = 64
WINDOW_CHARS = SEQ_LEN + 1
TRAIN_WINDOWS = 256
VAL_WINDOWS = 256
EPOCHS = 4
BATCH_SIZE = 8
HEADS = 2
HEAD_DIM = 16
RELATION_DIM = HEADS * HEAD_DIM
LAYERS = 6
LR = 8e-4
TRAIN_SOURCE_START = 100_263_168
VAL_SOURCE_START = 45_000_000
VAL_SOURCE_END = 50_000_000
VAL_SEED = 483_201
ORDER_SEED = 483_101
INIT_SEED = 483_301
BOOTSTRAP_SEED = 483_701
BOOTSTRAP_REPS = 5_000
DEADLINE_SECONDS = 600.0
COEFFICIENTS = (1, 2, 4, 8, 16, -32)


class GateError(RuntimeError):
    pass


def tensor_digest(tensors: list[torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def module_digest(module: nn.Module) -> str:
    return tensor_digest([value for _, value in module.state_dict().items()])


def load_data(char2idx: dict[str, int], train_windows: int, val_windows: int) -> dict[str, Any]:
    train_end = TRAIN_SOURCE_START + train_windows * WINDOW_CHARS
    with G432.CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(max(train_end, VAL_SOURCE_END))
    if len(text) < max(train_end, VAL_SOURCE_END):
        raise GateError("corpus shorter than registered regions")
    train_text = text[TRAIN_SOURCE_START:train_end]
    val_text = text[VAL_SOURCE_START:VAL_SOURCE_END]
    train_ids, train_oov = G432.encode_text(train_text, char2idx)
    val_ids, val_oov = G432.encode_text(val_text, char2idx)
    train_starts = np.arange(train_windows, dtype=np.int64) * WINDOW_CHARS
    val_starts = np.random.default_rng(VAL_SEED).choice(
        len(val_ids) - WINDOW_CHARS, size=val_windows, replace=False
    ).astype(np.int64)
    return {
        "train_ids": train_ids,
        "train_starts": train_starts,
        "val_ids": val_ids,
        "val_starts": val_starts,
        "audit": {
            "train_source": [TRAIN_SOURCE_START, train_end],
            "validation_source": [VAL_SOURCE_START, VAL_SOURCE_END],
            "train_windows": train_windows,
            "validation_windows": val_windows,
            "train_oov": train_oov,
            "validation_oov": val_oov,
            "train_validation_overlap": 0,
            "train_prior_100m_overlap": 0,
            "train_starts_sha256": hashlib.sha256(train_starts.tobytes()).hexdigest(),
            "validation_starts_sha256": hashlib.sha256(val_starts.tobytes()).hexdigest(),
        },
    }


def pack(ids: np.ndarray, starts: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = np.arange(WINDOW_CHARS, dtype=np.int64)
    rows = ids[starts[:, None] + offsets[None, :]]
    return (
        torch.as_tensor(rows[:, :-1], dtype=torch.long, device=device),
        torch.as_tensor(rows[:, 1:], dtype=torch.long, device=device),
    )


@torch.no_grad()
def capture_layer_tape(
    model: Any,
    ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    started: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    tape_chunks: list[torch.Tensor] = []
    target_chunks: list[torch.Tensor] = []
    official_q3_mismatches = 0
    layer_count_mismatches = 0
    for offset in range(0, len(starts), BATCH_SIZE):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise GateError("deadline exceeded while capturing layer tape")
        x, y = pack(ids, starts[offset : offset + BATCH_SIZE], device)
        _, official = model(x, return_states=True)
        state = model.encode_ids(x)
        layers: list[torch.Tensor] = []
        for layer in model.context_layers:
            state = layer(state, context_mode="full")
            layers.append(state)
        layer_count_mismatches += int(len(layers) != LAYERS)
        manual_q3 = torch.round(layers[-1].float() * 8.0).clamp(-32, 31)
        official_q3 = torch.round(official.float() * 8.0).clamp(-32, 31)
        official_q3_mismatches += int(torch.count_nonzero(manual_q3 != official_q3))
        tape_q3 = torch.stack([
            torch.round(value.float() * 8.0).clamp(-32, 31).to(torch.int8)
            for value in layers
        ], dim=1)
        tape_chunks.append(tape_q3.cpu())
        target_chunks.append(y.to(torch.int16).cpu())
    return torch.cat(tape_chunks), torch.cat(target_chunks), {
        "manual_official_final_q3_mismatches": official_q3_mismatches,
        "layer_count_mismatches": layer_count_mismatches,
    }


class TimeDepthQ3Attention(nn.Module):
    def __init__(self, core: Any, dim: int = 512) -> None:
        super().__init__()
        self.core = core
        self.dim = dim
        bound = 1.0 / math.sqrt(dim)
        self.query_shadow = nn.Parameter(torch.empty(RELATION_DIM, dim))
        self.key_shadow = nn.Parameter(torch.empty(RELATION_DIM, dim))
        self.value_shadow = nn.Parameter(torch.empty(RELATION_DIM, dim))
        nn.init.uniform_(self.query_shadow, -bound, bound)
        nn.init.uniform_(self.key_shadow, -bound, bound)
        nn.init.uniform_(self.value_shadow, -bound, bound)
        self.output = core.BitSliceLinear(RELATION_DIM, dim)
        self.gate_shadow = nn.Parameter(torch.full((dim,), -3.4))

    def _project(self, states: torch.Tensor, shadow: torch.Tensor) -> torch.Tensor:
        weights = self.core.hard_sign(shadow)
        projected = F.linear(self.core.fixed_word(states), weights)
        projected = projected / self.core.power_of_two_divisor(self.dim)
        return self.core.fixed_word(projected)

    def projected_qkv(
        self, tape: torch.Tensor, value_ownership_control: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, layers, length, _ = tape.shape
        final = tape[:, -1]
        value_tape = torch.roll(tape, shifts=1, dims=0) if value_ownership_control else tape
        query = self._project(final, self.query_shadow)
        key = self._project(tape, self.key_shadow)
        value = self._project(value_tape, self.value_shadow)
        query = query.view(batch, length, HEADS, HEAD_DIM).transpose(1, 2)
        key = key.permute(0, 2, 1, 3).reshape(batch, length * layers, RELATION_DIM)
        value = value.permute(0, 2, 1, 3).reshape(batch, length * layers, RELATION_DIM)
        key = key.view(batch, length * layers, HEADS, HEAD_DIM).transpose(1, 2)
        value = value.view(batch, length * layers, HEADS, HEAD_DIM).transpose(1, 2)
        return query, key, value

    def forward(
        self, tape: torch.Tensor, value_ownership_control: bool
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch, layers, length, _ = tape.shape
        final = tape[:, -1]
        query, key, value = self.projected_qkv(tape, value_ownership_control)
        score = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(HEAD_DIM)
        source_time = torch.arange(length, device=tape.device).repeat_interleave(layers)
        query_time = torch.arange(length, device=tape.device).view(length, 1)
        allowed = source_time.view(1, -1) <= query_time
        attention = torch.softmax(
            score.masked_fill(~allowed.view(1, 1, length, length * layers), -1e4).float(),
            dim=-1,
        ).to(score.dtype)
        mixed = torch.matmul(attention, value).transpose(1, 2).reshape(batch, length, RELATION_DIM)
        relation_word = self.output(mixed)
        gate = self.core.importance_word(self.gate_shadow) / 7.0
        corrected = self.core.fixed_word(final + 0.5 * gate * relation_word)
        top = attention.argmax(dim=-1)
        top_layer = top.remainder(layers)
        layer_ids = torch.arange(layers, device=tape.device).repeat(length)
        nonfinal_mass = attention[..., layer_ids != layers - 1].sum(-1)
        return corrected, {
            "query": query,
            "key": key,
            "value": value,
            "score": score,
            "attention": attention,
            "allowed": allowed,
            "top_layer": top_layer,
            "nonfinal_mass": nonfinal_mass,
            "relation_word": relation_word,
            "finite": torch.isfinite(corrected).all() & torch.isfinite(attention).all(),
        }


def parameter_vector(module: nn.Module) -> torch.Tensor:
    return torch.cat([value.detach().reshape(-1).cpu() for value in module.parameters()])


def relation_signs(module: TimeDepthQ3Attention) -> dict[str, torch.Tensor]:
    return {
        name: (getattr(module, name).detach() >= 0).cpu()
        for name in ("query_shadow", "key_shadow", "value_shadow")
    }


def clamp_latents(module: nn.Module) -> None:
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            parameter.clamp_(-4.0, 4.0) if name.endswith("gate_shadow") else parameter.clamp_(-1.0, 1.0)


def train_arm(
    core: Any,
    tape_cache: torch.Tensor,
    targets_cache: torch.Tensor,
    readout: G432.FrozenPM4Readout,
    control: bool,
    epochs: int,
    device: torch.device,
    started: float,
) -> tuple[TimeDepthQ3Attention, dict[str, Any]]:
    torch.manual_seed(INIT_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(INIT_SEED)
    adapter = TimeDepthQ3Attention(core).to(device)
    initial_vector = parameter_vector(adapter)
    initial_signs = relation_signs(adapter)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=LR, weight_decay=0.01)
    rng = np.random.default_rng(ORDER_SEED)
    steps = seen = finite_steps = nonzero_steps = 0
    history: list[dict[str, float]] = []
    for epoch in range(epochs):
        order = rng.permutation(len(tape_cache))
        loss_sum = batches = 0
        for offset in range(0, len(order), BATCH_SIZE):
            if time.perf_counter() - started > DEADLINE_SECONDS:
                raise GateError("deadline exceeded while training time-depth attention")
            indices = order[offset : offset + BATCH_SIZE]
            if len(indices) < 2:
                continue
            tape = tape_cache[indices].to(device=device, dtype=torch.float32) / 8.0
            targets = targets_cache[indices].to(device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            corrected, diagnostics = adapter(tape, control)
            logits = readout.surrogate(corrected)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            if not torch.isfinite(loss) or not bool(diagnostics["finite"]):
                raise GateError("nonfinite time-depth attention training")
            loss.backward()
            gradients = [parameter.grad for parameter in adapter.parameters() if parameter.grad is not None]
            finite_steps += int(all(bool(torch.isfinite(gradient).all()) for gradient in gradients))
            nonzero_steps += int(sum(int(torch.count_nonzero(gradient)) for gradient in gradients) > 0)
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            clamp_latents(adapter)
            loss_sum += float(loss.detach())
            batches += 1
            steps += 1
            seen += int(targets.numel())
        history.append({"epoch": epoch + 1, "mean_loss": loss_sum / max(batches, 1)})
    final_vector = parameter_vector(adapter)
    final_signs = relation_signs(adapter)
    sign_flip = float(torch.stack([
        (initial_signs[name] != final_signs[name]).float().mean() for name in initial_signs
    ]).mean())
    return adapter, {
        "steps": steps,
        "seen_next_tokens": seen,
        "parameter_changed_fraction": float((initial_vector != final_vector).float().mean()),
        "qkv_sign_flip_fraction": sign_flip,
        "finite_gradient_steps": finite_steps,
        "nonzero_gradient_steps": nonzero_steps,
        "nonfinite_parameters": int(sum(torch.count_nonzero(~parameter.isfinite()).item() for parameter in adapter.parameters())),
        "history": history,
    }


def int6_bits(word: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    integer = torch.round(word * 8.0).to(torch.int64)
    unsigned = integer & 63
    bits = torch.stack([(unsigned >> shift) & 1 for shift in range(6)], dim=-1)
    return integer, bits


@torch.no_grad()
def xnor_audit(adapter: TimeDepthQ3Attention, tape_cache: torch.Tensor, device: torch.device) -> dict[str, Any]:
    tape = tape_cache[:2].to(device=device, dtype=torch.float32) / 8.0
    _, diagnostics = adapter(tape, False)
    query, key = diagnostics["query"], diagnostics["key"]
    q_int, q_bits = int6_bits(query)
    k_int, k_bits = int6_bits(key)
    direct = (q_int.unsqueeze(-2) * k_int.unsqueeze(-3)).sum(-1)
    matches = torch.zeros_like(direct)
    for i, ci in enumerate(COEFFICIENTS):
        for j, cj in enumerate(COEFFICIENTS):
            count = (q_bits[..., i].unsqueeze(-2) == k_bits[..., j].unsqueeze(-3)).sum(-1)
            matches.add_(ci * cj * count.to(torch.int64))
    rebuilt = (matches - HEAD_DIM - q_int.sum(-1).unsqueeze(-1) - k_int.sum(-1).unsqueeze(-2)) // 2
    attention = diagnostics["attention"]
    allowed = diagnostics["allowed"].view(1, 1, SEQ_LEN, SEQ_LEN * LAYERS)
    qkv_mismatch = sum(
        int(torch.count_nonzero(value != adapter.core.fixed_word(value)))
        for value in (query, key, diagnostics["value"])
    )
    return {
        "q3_dot_xnor_mismatches": int(torch.count_nonzero(direct != rebuilt)),
        "qkv_q3_mismatches": qkv_mismatch,
        "future_attention_nonzero": int(torch.count_nonzero(attention.masked_select(~allowed))),
        "row_sum_max_error": float((attention.sum(-1) - 1.0).abs().max()),
        "tested_scores": int(direct.numel()),
        "xnor_plane_pairs_per_score": 36,
    }


@torch.no_grad()
def activation_audit(
    tape_cache: torch.Tensor,
    main: TimeDepthQ3Attention,
    control: TimeDepthQ3Attention,
    readout: G432.FrozenPM4Readout,
    device: torch.device,
) -> dict[str, Any]:
    changed = total = argmax_diff = predictions = top_nonfinal = top_total = 0
    nonfinal_mass_sum = 0.0
    top_layers = torch.zeros(LAYERS, dtype=torch.int64)
    for offset in range(0, len(tape_cache), BATCH_SIZE):
        tape = tape_cache[offset : offset + BATCH_SIZE].to(device=device, dtype=torch.float32) / 8.0
        final = tape[:, -1]
        main_state, diagnostics = main(tape, False)
        control_state, _ = control(tape, True)
        changed += int(torch.count_nonzero(main_state != final))
        total += int(final.numel())
        main_pred = readout.exact(main_state).argmax(-1)
        control_pred = readout.exact(control_state).argmax(-1)
        argmax_diff += int(torch.count_nonzero(main_pred != control_pred))
        predictions += int(main_pred.numel())
        top_layer = diagnostics["top_layer"].detach().cpu()
        top_nonfinal += int(torch.count_nonzero(top_layer != LAYERS - 1))
        top_total += int(top_layer.numel())
        top_layers += torch.bincount(top_layer.reshape(-1), minlength=LAYERS)
        nonfinal_mass_sum += float(diagnostics["nonfinal_mass"].sum())
    return {
        "main_state_change_fraction": changed / max(total, 1),
        "main_control_argmax_difference_fraction": argmax_diff / max(predictions, 1),
        "nonfinal_attention_mass_fraction": nonfinal_mass_sum / max(top_total, 1),
        "top_nonfinal_layer_fraction": top_nonfinal / max(top_total, 1),
        "unique_top_layers": int(torch.count_nonzero(top_layers)),
        "top_layer_counts": [int(value) for value in top_layers.tolist()],
    }


@torch.no_grad()
def quality_score(
    tape_cache: torch.Tensor,
    targets_cache: torch.Tensor,
    main: TimeDepthQ3Attention,
    control: TimeDepthQ3Attention,
    readout: G432.FrozenPM4Readout,
    device: torch.device,
) -> dict[str, Any]:
    losses = {name: [] for name in ("base", "main", "control")}
    correct = {name: 0 for name in losses}
    total = 0
    for offset in range(0, len(tape_cache), BATCH_SIZE):
        tape = tape_cache[offset : offset + BATCH_SIZE].to(device=device, dtype=torch.float32) / 8.0
        targets = targets_cache[offset : offset + BATCH_SIZE].to(device=device, dtype=torch.long)
        main_state, _ = main(tape, False)
        control_state, _ = control(tape, True)
        states = {"base": tape[:, -1], "main": main_state, "control": control_state}
        for name, state in states.items():
            logits = readout.exact(state)
            token_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
            ).reshape(len(tape), SEQ_LEN)
            losses[name].append(token_loss.mean(-1).cpu().numpy())
            correct[name] += int(torch.count_nonzero(logits.argmax(-1) == targets))
        total += int(targets.numel())
    window = {name: np.concatenate(values) / math.log(2.0) for name, values in losses.items()}
    return {
        "arms": {
            name: {"bpc": float(value.mean()), "accuracy": correct[name] / max(total, 1)}
            for name, value in window.items()
        },
        "main_minus_base_window_bpc": window["main"] - window["base"],
        "main_minus_control_window_bpc": window["main"] - window["control"],
    }


def paired_summary(delta: np.ndarray, seed_offset: int) -> dict[str, Any]:
    rng = np.random.default_rng(BOOTSTRAP_SEED + seed_offset)
    indices = rng.integers(0, len(delta), size=(BOOTSTRAP_REPS, len(delta)))
    boot = delta[indices].mean(axis=1)
    wins = int(np.sum(delta < 0))
    losses = int(np.sum(delta > 0))
    return {
        "mean_delta_bpc": float(delta.mean()),
        "net_win_fraction": (wins - losses) / max(len(delta), 1),
        "bootstrap_95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
    }


def run(self_test: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not self_test:
        raise GateError("483P registered direct run requires CUDA")
    if G432.sha256_file(G432.CHECKPOINT) != G432.EXPECTED_CHECKPOINT:
        raise GateError("checkpoint hash mismatch")
    if G432.sha256_file(G432.ARTIFACT) != G432.EXPECTED_ARTIFACT:
        raise GateError("PM4 artifact hash mismatch")
    core = G432.import_file(G432.CORE_PATH, "glim3_483_core")
    core.DEVICE = device
    core.SEQ_LEN = SEQ_LEN
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    g408 = G432.import_file(G432.G408_PATH, "glim3_483_g408")
    payload = torch.load(G432.CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    artifact = torch.load(G432.ARTIFACT, map_location="cpu", weights_only=False)
    model, probe = G432.build_model(core, payload, device)
    probe.load_state_dict(artifact["main_probe_state"], strict=True)
    readout = G432.FrozenPM4Readout(g408.compile_head(probe)).to(device).eval()
    body_before = module_digest(model)
    readout_before = module_digest(readout)

    train_windows = 4 if self_test else TRAIN_WINDOWS
    val_windows = 4 if self_test else VAL_WINDOWS
    epochs = 1 if self_test else EPOCHS
    data = load_data(payload["char2idx"], train_windows, val_windows)
    train_tape, train_targets, train_capture = capture_layer_tape(
        model, data["train_ids"], data["train_starts"], device, started
    )
    val_tape, val_targets, val_capture = capture_layer_tape(
        model, data["val_ids"], data["val_starts"], device, started
    )
    main, main_training = train_arm(core, train_tape, train_targets, readout, False, epochs, device, started)
    control, control_training = train_arm(core, train_tape, train_targets, readout, True, epochs, device, started)
    xnor = xnor_audit(main, val_tape, device)
    activation = activation_audit(val_tape, main, control, readout, device)
    body_after = module_digest(model)
    readout_after = module_digest(readout)

    input_gates = {
        "checkpoint_and_pm4_exact": True,
        "checkpoint_complete_100m": payload.get("complete") is True and int(payload.get("data_m", -1)) == 100,
        "oov_zero": data["audit"]["train_oov"] == data["audit"]["validation_oov"] == 0,
        "train_validation_overlap_zero": data["audit"]["train_validation_overlap"] == 0,
        "six_layers_exact": train_capture["layer_count_mismatches"] == val_capture["layer_count_mismatches"] == 0,
        "manual_official_final_q3_exact": train_capture["manual_official_final_q3_mismatches"] == val_capture["manual_official_final_q3_mismatches"] == 0,
        "body_frozen": body_before == body_after,
        "pm4_frozen": readout_before == readout_after,
        "no_external_human_candidate": True,
    }
    direct_gates = {
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "qkv_q3_exact": xnor["qkv_q3_mismatches"] == 0,
        "causal_exact": xnor["future_attention_nonzero"] == 0,
        "rows_normalized": xnor["row_sum_max_error"] <= 1e-6,
        "nonfinal_mass_ge_20pct": activation["nonfinal_attention_mass_fraction"] >= 0.20,
        "top_nonfinal_ge_20pct": activation["top_nonfinal_layer_fraction"] >= 0.20,
        "three_or_more_top_layers": activation["unique_top_layers"] >= 3,
        "state_change_ge_20pct": activation["main_state_change_fraction"] >= 0.20,
        "ownership_argmax_difference_ge_20pct": activation["main_control_argmax_difference_fraction"] >= 0.20,
        "main_qkv_signs_changed": main_training["qkv_sign_flip_fraction"] > 0,
        "control_qkv_signs_changed": control_training["qkv_sign_flip_fraction"] > 0,
        "all_gradients_finite_nonzero": (
            main_training["finite_gradient_steps"] == main_training["nonzero_gradient_steps"] == main_training["steps"]
            and control_training["finite_gradient_steps"] == control_training["nonzero_gradient_steps"] == control_training["steps"]
        ),
        "parameters_finite": main_training["nonfinite_parameters"] == control_training["nonfinite_parameters"] == 0,
    }
    quality: dict[str, Any] | None = None
    quality_gates: dict[str, bool] | None = None
    if self_test or (all(input_gates.values()) and all(direct_gates.values())):
        raw = quality_score(val_tape, val_targets, main, control, readout, device)
        base_pair = paired_summary(raw.pop("main_minus_base_window_bpc"), 0)
        control_pair = paired_summary(raw.pop("main_minus_control_window_bpc"), 1)
        quality = {**raw, "main_vs_base": base_pair, "main_vs_control": control_pair}
        quality_gates = {
            "main_bpc_improves_base_ge_0_02": quality["arms"]["base"]["bpc"] - quality["arms"]["main"]["bpc"] >= 0.02,
            "main_bpc_improves_control_ge_0_02": quality["arms"]["control"]["bpc"] - quality["arms"]["main"]["bpc"] >= 0.02,
            "main_accuracy_nonregression": quality["arms"]["main"]["accuracy"] >= quality["arms"]["base"]["accuracy"],
            "base_net_win_ge_20pct": base_pair["net_win_fraction"] >= 0.20,
            "control_net_win_ge_20pct": control_pair["net_win_fraction"] >= 0.20,
            "base_bootstrap_upper_lt_zero": base_pair["bootstrap_95"][1] < 0,
            "control_bootstrap_upper_lt_zero": control_pair["bootstrap_95"][1] < 0,
        }
    elapsed = time.perf_counter() - started
    budget_gate = elapsed <= DEADLINE_SECONDS
    if self_test:
        verdict = "GLIM3_483P_SELF_TEST_PASS" if quality is not None else "GLIM3_483P_SELF_TEST_FAIL"
    elif not all(input_gates.values()) or not budget_gate:
        verdict = "GLIM3_483P_INVALID"
    elif not all(direct_gates.values()):
        verdict = "GLIM3_483P_NO_SCORE_STOP"
    elif quality_gates is not None and all(quality_gates.values()):
        verdict = "GLIM3_483P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT"
    else:
        verdict = "GLIM3_483P_QUALITY_FAIL_CLOSE_TIME_DEPTH_ATTENTION"
    result = {
        "verdict": verdict,
        "code_version": CODE_VERSION,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "configuration": {
            "sequence_length": SEQ_LEN,
            "layers": LAYERS,
            "heads": HEADS,
            "head_dim": HEAD_DIM,
            "train_windows": train_windows,
            "validation_windows": val_windows,
            "epochs": epochs,
            "batch_size": BATCH_SIZE,
            "qkv_q3": True,
            "qk_xnor_plane_pairs": 36,
            "body_frozen": True,
            "pm4_frozen": True,
        },
        "data": data["audit"],
        "capture": {"train": train_capture, "validation": val_capture},
        "training": {"main": main_training, "value_ownership_control": control_training},
        "xnor": xnor,
        "activation": activation,
        "input_gates": input_gates,
        "direct_gates": direct_gates,
        "quality": quality,
        "quality_gates": quality_gates,
        "elapsed_seconds": elapsed,
        "budget_le_600_seconds": budget_gate,
        "asset_hashes": {
            "code": G432.sha256_file(Path(__file__)),
            "card": G432.sha256_file(CARD),
            "checkpoint": G432.sha256_file(G432.CHECKPOINT),
            "pm4_artifact": G432.sha256_file(G432.ARTIFACT),
        },
        "claim_boundary": "frozen official 100M GLIM3/PM4 primary screen; independent split required before quality promotion",
    }
    G432.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_483P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        quality = result["quality"]["arms"]
        print(f"품질 개선 후보: BPC {quality['base']['bpc']:.6f} -> {quality['main']['bpc']:.6f}")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
