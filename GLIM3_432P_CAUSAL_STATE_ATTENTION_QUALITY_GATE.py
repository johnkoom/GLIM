#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 432P: frozen-body causal state-attention quality oracle.

The GLIM3 body and PM4 whole-vocabulary readout stay frozen.  Only one causal
self-attention residual adapter learns from natural next characters.  A matched
control preserves keys, values, time positions, and work while rolling value
ownership across documents in the same batch.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
CORE_PATH = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
ARTIFACT = ROOT / "_glim3_411p_local" / "glim3_411p_dense_head.pt"
CARD = ROOT / "GLIM3_432P_자동상태어텐션_품질직접관문_CARD.md"
OUTPUT = ROOT / "_glim3_432p_local" / "glim3_432p_results.json"
CORPUS = Path(os.environ.get("GLIM_CORPUS_PATH", r"D:\COPURS_말뭉치\korean_corpus.txt"))

CODE_VERSION = "GLIM3_432P_CAUSAL_STATE_ATTENTION_QUALITY_GATE_V1"
EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
EXPECTED_ARTIFACT = "bf40533f76cd7fc24e3e48ac1fce07468572ba5001f87ccb6efb0695b0290f1a"
SEQ_LEN = 256
WINDOW_CHARS = SEQ_LEN + 1
TRAIN_WINDOWS = 256
VAL_WINDOWS = 256
TRAIN_SOURCE_START = 100_263_168
TRAIN_SOURCE_END = TRAIN_SOURCE_START + TRAIN_WINDOWS * WINDOW_CHARS
VAL_SOURCE_START = 45_000_000
VAL_SOURCE_END = 50_000_000
VAL_SEED = 432_201
ORDER_SEED = 432_101
INIT_SEED = 432_301
BOOTSTRAP_SEED = 432_701
BOOTSTRAP_REPS = 5_000
BATCH_SIZE = 8
EPOCHS = 4
LR = 1e-3
HEADS = 4
HEAD_DIM = 32
ATTN_DIM = HEADS * HEAD_DIM
DEADLINE_SECONDS = 600.0


class GateError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def import_file(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def round_divide_even_torch(numerator: torch.Tensor, denominator: int) -> torch.Tensor:
    negative = numerator < 0
    absolute = torch.where(negative, -numerator, numerator)
    quotient = torch.div(absolute, denominator, rounding_mode="floor")
    remainder = absolute - quotient * denominator
    increment = (2 * remainder > denominator) | (
        (2 * remainder == denominator) & ((quotient & 1) != 0)
    )
    rounded = quotient + increment.to(quotient.dtype)
    return torch.where(negative, -rounded, rounded)


class FixedQ3STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, values: torch.Tensor) -> torch.Tensor:
        return torch.round(values * 8.0).clamp(-32, 31) / 8.0

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        return (gradient,)


def q3(values: torch.Tensor) -> torch.Tensor:
    return FixedQ3STE.apply(values)


class FrozenPM4Readout(nn.Module):
    def __init__(self, compiled: dict[str, Any]) -> None:
        super().__init__()
        self.register_buffer(
            "weight_q3", torch.from_numpy(compiled["weight_q3"]).to(torch.float32)
        )
        self.register_buffer(
            "scale", torch.from_numpy(compiled["scale_q30"]).to(torch.float32) / float(1 << 30)
        )
        self.register_buffer(
            "bias", torch.from_numpy(compiled["bias_q30"]).to(torch.float32) / float(1 << 30)
        )
        self.register_buffer(
            "scale_q30", torch.from_numpy(compiled["scale_q30"]).to(torch.int64)
        )
        self.register_buffer(
            "bias_q30", torch.from_numpy(compiled["bias_q30"]).to(torch.int64)
        )

    @staticmethod
    def _with_unknown(valid: torch.Tensor) -> torch.Tensor:
        unknown = torch.full_like(valid[..., :1], -1e4)
        return torch.cat((unknown, valid), dim=-1)

    def surrogate(self, states: torch.Tensor) -> torch.Tensor:
        states = q3(states)
        valid = F.linear(states, self.weight_q3)
        valid = valid * self.scale + self.bias
        return self._with_unknown(valid)

    @torch.no_grad()
    def exact(self, states: torch.Tensor) -> torch.Tensor:
        state_int = torch.round(states.float() * 8.0).clamp(-32, 31)
        # Every product and sum is an integer below 2^24, so float32 matmul is
        # exact before the explicit int64 Q30 rounding below.
        dot = F.linear(state_int, self.weight_q3).round().to(torch.int64)
        numerator = dot * self.scale_q30
        valid_q30 = round_divide_even_torch(numerator, 8) + self.bias_q30
        valid = valid_q30.to(torch.float32) / float(1 << 30)
        return self._with_unknown(valid)


class CausalStateAttention(nn.Module):
    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.dim = dim
        self.query = nn.Linear(dim, ATTN_DIM, bias=False)
        self.key = nn.Linear(dim, ATTN_DIM, bias=False)
        self.value = nn.Linear(dim, ATTN_DIM, bias=False)
        self.output = nn.Linear(ATTN_DIM, dim, bias=False)
        self.gate = nn.Parameter(torch.full((dim,), 1.0 / 8.0))
        nn.init.zeros_(self.output.weight)

    def forward(
        self, states: torch.Tensor, value_ownership_control: bool
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch, length, _ = states.shape
        query = self.query(states).view(batch, length, HEADS, HEAD_DIM).transpose(1, 2)
        key = self.key(states).view(batch, length, HEADS, HEAD_DIM).transpose(1, 2)
        value_source = torch.roll(states, shifts=1, dims=0) if value_ownership_control else states
        value = self.value(value_source).view(batch, length, HEADS, HEAD_DIM).transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(HEAD_DIM)
        future = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=states.device), diagonal=1
        )
        scores = scores.masked_fill(future, float("-inf"))
        weights = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
        mixed = torch.matmul(weights, value).transpose(1, 2).reshape(batch, length, ATTN_DIM)
        residual = q3(self.output(mixed))
        gate = q3(self.gate).reshape(1, 1, self.dim)
        corrected = q3(states + gate * residual)
        top_index = weights.argmax(dim=-1)
        positions = torch.arange(length, device=states.device).reshape(1, 1, length)
        return corrected, {
            "residual": residual,
            "top_is_self": top_index == positions,
            "weights_finite": torch.isfinite(weights).all(),
        }


def build_model(core: Any, payload: dict[str, Any], device: torch.device) -> tuple[Any, Any]:
    frame_table = payload["model_state"]["frame_table"].detach().float()
    bundle = SimpleNamespace(frame_table=frame_table, char2idx=payload["char2idx"])
    model, probe = core._build_model_101(bundle)
    model.load_state_dict(payload["model_state"], strict=True)
    core._set_assembly_scale_101(model, core.ASSEMBLY_WARMUP_STEPS_101)
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, probe


def encode_text(text: str, char2idx: dict[str, int]) -> tuple[np.ndarray, int]:
    values = np.fromiter(
        (char2idx.get(character, 0) for character in text),
        dtype=np.int32,
        count=len(text),
    )
    return values, int(np.sum(values == 0))


def load_data(char2idx: dict[str, int], train_windows: int, val_windows: int) -> dict[str, Any]:
    train_end = TRAIN_SOURCE_START + train_windows * WINDOW_CHARS
    with CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(max(train_end, VAL_SOURCE_END))
    if len(text) < max(train_end, VAL_SOURCE_END):
        raise GateError("corpus is shorter than the registered regions")
    train_text = text[TRAIN_SOURCE_START:train_end]
    val_text = text[VAL_SOURCE_START:VAL_SOURCE_END]
    del text
    train_ids, train_oov = encode_text(train_text, char2idx)
    val_ids, val_oov = encode_text(val_text, char2idx)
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
    x = torch.as_tensor(rows[:, :-1], dtype=torch.long, device=device)
    y = torch.as_tensor(rows[:, 1:], dtype=torch.long, device=device)
    return x, y


@torch.no_grad()
def capture_states(
    model: Any,
    ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    deadline_started: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    state_chunks: list[torch.Tensor] = []
    target_chunks: list[torch.Tensor] = []
    for offset in range(0, len(starts), BATCH_SIZE):
        if time.perf_counter() - deadline_started > DEADLINE_SECONDS:
            raise GateError("deadline exceeded while capturing frozen GLIM states")
        x, y = pack(ids, starts[offset : offset + BATCH_SIZE], device)
        _, states = model(x, return_states=True)
        state_q3 = torch.round(states.float() * 8.0).clamp(-32, 31).to(torch.int8)
        state_chunks.append(state_q3.cpu())
        target_chunks.append(y.to(torch.int16).cpu())
    return torch.cat(state_chunks), torch.cat(target_chunks)


def parameter_vector(module: nn.Module) -> torch.Tensor:
    return torch.cat([parameter.detach().reshape(-1).cpu() for parameter in module.parameters()])


def train_arm(
    cached_states: torch.Tensor,
    cached_targets: torch.Tensor,
    readout: FrozenPM4Readout,
    control: bool,
    epochs: int,
    device: torch.device,
    deadline_started: float,
) -> tuple[CausalStateAttention, dict[str, Any]]:
    torch.manual_seed(INIT_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(INIT_SEED)
    adapter = CausalStateAttention().to(device)
    initial = parameter_vector(adapter)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=LR, weight_decay=0.01)
    order_rng = np.random.default_rng(ORDER_SEED)
    history: list[dict[str, float]] = []
    steps = 0
    seen_tokens = 0
    for epoch in range(epochs):
        order = order_rng.permutation(len(cached_states))
        loss_sum = 0.0
        for offset in range(0, len(order), BATCH_SIZE):
            if time.perf_counter() - deadline_started > DEADLINE_SECONDS:
                raise GateError("deadline exceeded while training attention adapter")
            indices = order[offset : offset + BATCH_SIZE]
            if len(indices) < 2:
                continue
            states = cached_states[indices].to(device=device, dtype=torch.float32) / 8.0
            targets = cached_targets[indices].to(device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            corrected, diagnostics = adapter(states, control)
            logits = readout.surrogate(corrected)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            if not torch.isfinite(loss) or not bool(diagnostics["weights_finite"]):
                raise GateError("nonfinite attention training value")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach())
            steps += 1
            seen_tokens += int(targets.numel())
        history.append({"epoch": epoch + 1, "mean_loss": loss_sum / max(len(order) // BATCH_SIZE, 1)})
    final = parameter_vector(adapter)
    changed = float(torch.mean((final != initial).to(torch.float32)))
    nonfinite = int(sum(torch.count_nonzero(~torch.isfinite(p)).item() for p in adapter.parameters()))
    return adapter, {
        "steps": steps,
        "seen_next_tokens": seen_tokens,
        "parameter_changed_fraction": changed,
        "nonfinite_parameters": nonfinite,
        "history": history,
    }


@torch.no_grad()
def activation_audit(
    base_states: torch.Tensor,
    ordered: CausalStateAttention,
    control: CausalStateAttention,
    readout: FrozenPM4Readout,
    device: torch.device,
) -> dict[str, Any]:
    residual_nonzero = 0
    residual_total = 0
    self_top = 0
    top_total = 0
    argmax_difference = 0
    prediction_total = 0
    for offset in range(0, len(base_states), BATCH_SIZE):
        states = base_states[offset : offset + BATCH_SIZE].to(device=device, dtype=torch.float32) / 8.0
        main_states, main_diag = ordered(states, False)
        control_states, _ = control(states, True)
        residual_nonzero += int(torch.count_nonzero(main_states != states).item())
        residual_total += int(states.numel())
        self_top += int(torch.count_nonzero(main_diag["top_is_self"]).item())
        top_total += int(main_diag["top_is_self"].numel())
        main_pred = readout.exact(main_states).argmax(dim=-1)
        control_pred = readout.exact(control_states).argmax(dim=-1)
        argmax_difference += int(torch.count_nonzero(main_pred != control_pred).item())
        prediction_total += int(main_pred.numel())
    return {
        "ordered_residual_nonzero_fraction": residual_nonzero / max(residual_total, 1),
        "ordered_control_argmax_difference_fraction": argmax_difference / max(prediction_total, 1),
        "ordered_top_is_self_fraction": self_top / max(top_total, 1),
        "tokens": prediction_total,
    }


@torch.no_grad()
def quality_score(
    base_states: torch.Tensor,
    targets: torch.Tensor,
    ordered: CausalStateAttention,
    control: CausalStateAttention,
    readout: FrozenPM4Readout,
    device: torch.device,
) -> dict[str, Any]:
    window_ce = {"base": [], "ordered": [], "control": []}
    correct = {"base": 0, "ordered": 0, "control": 0}
    tokens = 0
    for offset in range(0, len(base_states), BATCH_SIZE):
        states = base_states[offset : offset + BATCH_SIZE].to(device=device, dtype=torch.float32) / 8.0
        y = targets[offset : offset + BATCH_SIZE].to(device=device, dtype=torch.long)
        ordered_states, _ = ordered(states, False)
        control_states, _ = control(states, True)
        logits_by_arm = {
            "base": readout.exact(states),
            "ordered": readout.exact(ordered_states),
            "control": readout.exact(control_states),
        }
        for name, logits in logits_by_arm.items():
            losses = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none"
            ).reshape(len(states), SEQ_LEN)
            window_ce[name].extend(losses.mean(dim=1).cpu().tolist())
            correct[name] += int(torch.count_nonzero(logits.argmax(dim=-1) == y).item())
        tokens += int(y.numel())
    arrays = {name: np.asarray(values, dtype=np.float64) / math.log(2.0) for name, values in window_ce.items()}
    metrics: dict[str, Any] = {"tokens": tokens}
    for name in ("base", "ordered", "control"):
        metrics[name] = {
            "bpc": float(arrays[name].mean()),
            "accuracy": float(correct[name] / tokens),
        }
    metrics["ordered_minus_base_window_bpc"] = arrays["ordered"] - arrays["base"]
    metrics["ordered_minus_control_window_bpc"] = arrays["ordered"] - arrays["control"]
    return metrics


def paired_summary(delta: np.ndarray, seed_offset: int) -> dict[str, Any]:
    wins = int(np.sum(delta < 0))
    losses = int(np.sum(delta > 0))
    ties = int(np.sum(delta == 0))
    net_win = (wins - losses) / len(delta)
    rng = np.random.default_rng(BOOTSTRAP_SEED + seed_offset)
    indices = rng.integers(0, len(delta), size=(BOOTSTRAP_REPS, len(delta)))
    boot = delta[indices].mean(axis=1)
    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "net_win_fraction": float(net_win),
        "mean_delta_bpc": float(delta.mean()),
        "bootstrap_95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
    }


def run(self_test: bool) -> dict[str, Any]:
    started = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not self_test:
        raise GateError("registered 432P direct gate requires CUDA")
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise GateError("checkpoint hash mismatch")
    if sha256_file(ARTIFACT) != EXPECTED_ARTIFACT:
        raise GateError("PM4 artifact hash mismatch")
    core = import_file(CORE_PATH, "glim3_432_core")
    core.DEVICE = device
    core.SEQ_LEN = SEQ_LEN
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    g408 = import_file(G408_PATH, "glim3_432_g408")
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    if payload.get("complete") is not True or int(payload.get("data_m", -1)) != 100:
        raise GateError("checkpoint completion contract mismatch")
    artifact = torch.load(ARTIFACT, map_location="cpu", weights_only=False)
    model, probe = build_model(core, payload, device)
    probe.load_state_dict(artifact["main_probe_state"], strict=True)
    compiled = g408.compile_head(probe)
    readout = FrozenPM4Readout(compiled).to(device).eval()

    train_windows = 4 if self_test else TRAIN_WINDOWS
    val_windows = 4 if self_test else VAL_WINDOWS
    epochs = 1 if self_test else EPOCHS
    data = load_data(payload["char2idx"], train_windows, val_windows)
    train_states, train_targets = capture_states(
        model, data["train_ids"], data["train_starts"], device, started
    )
    val_states, val_targets = capture_states(
        model, data["val_ids"], data["val_starts"], device, started
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ordered, ordered_train = train_arm(
        train_states, train_targets, readout, False, epochs, device, started
    )
    control, control_train = train_arm(
        train_states, train_targets, readout, True, epochs, device, started
    )
    activation = activation_audit(val_states, ordered, control, readout, device)
    activation_gates = {
        "ordered_residual_nonzero_ge_20pct": activation["ordered_residual_nonzero_fraction"] >= 0.20,
        "ordered_control_argmax_difference_ge_20pct": activation["ordered_control_argmax_difference_fraction"] >= 0.20,
        "ordered_not_self_saturated": activation["ordered_top_is_self_fraction"] < 0.80,
        "ordered_parameter_change_ge_1pct": ordered_train["parameter_changed_fraction"] >= 0.01,
        "control_parameter_change_ge_1pct": control_train["parameter_changed_fraction"] >= 0.01,
        "nonfinite_zero": ordered_train["nonfinite_parameters"] == control_train["nonfinite_parameters"] == 0,
    }
    quality: dict[str, Any] | None = None
    quality_gates: dict[str, bool] | None = None
    if self_test or all(activation_gates.values()):
        raw_quality = quality_score(val_states, val_targets, ordered, control, readout, device)
        base_delta = raw_quality.pop("ordered_minus_base_window_bpc")
        control_delta = raw_quality.pop("ordered_minus_control_window_bpc")
        base_pair = paired_summary(base_delta, 0)
        control_pair = paired_summary(control_delta, 1)
        quality = {**raw_quality, "ordered_vs_base": base_pair, "ordered_vs_control": control_pair}
        quality_gates = {
            "ordered_bpc_improves_base_ge_0_02": quality["base"]["bpc"] - quality["ordered"]["bpc"] >= 0.02,
            "ordered_bpc_improves_control_ge_0_02": quality["control"]["bpc"] - quality["ordered"]["bpc"] >= 0.02,
            "ordered_base_net_win_ge_20pct": base_pair["net_win_fraction"] >= 0.20,
            "ordered_control_net_win_ge_20pct": control_pair["net_win_fraction"] >= 0.20,
            "ordered_accuracy_nonregression": quality["ordered"]["accuracy"] >= quality["base"]["accuracy"],
            "ordered_base_bootstrap_upper_lt_zero": base_pair["bootstrap_95"][1] < 0.0,
            "ordered_control_bootstrap_upper_lt_zero": control_pair["bootstrap_95"][1] < 0.0,
        }
    elapsed = time.perf_counter() - started
    input_gates = {
        "checkpoint_and_artifact_exact": True,
        "checkpoint_complete_100m": payload.get("complete") is True and int(payload.get("data_m", -1)) == 100,
        "vocabulary_2561_unknown_zero": len(payload["char2idx"]) == 2561 and payload["char2idx"].get("<UNK>") == 0,
        "oov_zero": data["audit"]["train_oov"] == data["audit"]["validation_oov"] == 0,
        "train_validation_overlap_zero": data["audit"]["train_validation_overlap"] == 0,
        "no_external_human_label_candidate": True,
        "budget_le_600_seconds": elapsed <= DEADLINE_SECONDS,
    }
    if self_test:
        verdict = "GLIM3_432P_SELF_TEST_PASS" if quality is not None else "GLIM3_432P_SELF_TEST_FAIL"
    elif not all(input_gates.values()):
        verdict = "GLIM3_432P_INVALID"
    elif not all(activation_gates.values()):
        verdict = "GLIM3_432P_NO_SCORE_STOP"
    elif quality_gates is not None and all(quality_gates.values()):
        verdict = "GLIM3_432P_ATTENTION_ORACLE_QUALITY_PASS"
    else:
        verdict = "GLIM3_432P_ATTENTION_ORACLE_QUALITY_FAIL"
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "configuration": {
            "sequence_length": SEQ_LEN,
            "train_windows": train_windows,
            "validation_windows": val_windows,
            "epochs": epochs,
            "batch_size": BATCH_SIZE,
            "heads": HEADS,
            "head_dim": HEAD_DIM,
            "learning_rate": LR,
            "body_frozen": True,
            "pm4_readout_frozen": True,
            "attention_float_oracle": True,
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
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
            "checkpoint": sha256_file(CHECKPOINT),
            "pm4_artifact": sha256_file(ARTIFACT),
        },
        "official_score_before": {"learning": 58, "inference": 66, "output": 38},
        "official_score_after": {"learning": 58, "inference": 66, "output": 38},
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "claim_boundary": (
            "frozen 100M GLIM3 plus one float causal-attention oracle; "
            "no packed-XNOR attention or official quality-score claim"
        ),
        "elapsed_seconds": elapsed,
    }
    atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_432P_ATTENTION_ORACLE_QUALITY_PASS":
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
