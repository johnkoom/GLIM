#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 493P: same-origin native Q3/XNOR relation memory screen."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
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


ROOT = Path(__file__).resolve().parent
CORE_PATH = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
XNOR_PATH = ROOT / "GLIM3_489A_Q3_XNOR_SIGN_RELATION_INDEPENDENT.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
CARD = ROOT / "GLIM3_493P_Q3_XNOR_토착관계기억_CARD.md"
OUTPUT = ROOT / "_glim3_493p_local" / "glim3_493p_results.json"
CORPUS = Path(os.environ.get("GLIM_CORPUS_PATH", r"D:\COPURS_말뭉치\korean_corpus.txt"))

CODE_VERSION = "GLIM3_493P_NATIVE_RELATION_MEMORY_V1"
EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
DIM = 64
SEQ_LEN = 256
TRAIN_WINDOWS = 64
VAL_WINDOWS = 64
DIRECT_WINDOWS = 32
QUALITY_WINDOWS = 32
TRAIN_SOURCE_START = 100_263_168
VAL_SOURCE_START = 45_000_000
VAL_SOURCE_END = 50_000_000
VAL_SEED = 493_201
ORDER_SEED = 493_101
INIT_SEED = 493_301
BOOTSTRAP_SEED = 493_701
BOOTSTRAP_REPS = 5_000
BATCH_SIZE = 4
EPOCHS = 4
LR = 8e-4
WEIGHT_DECAY = 0.01
DEADLINE_SECONDS = 600.0


class GateError(RuntimeError):
    pass


def import_file(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in state.items():
        digest.update(name.encode("utf-8"))
        tensor = value.detach().contiguous().cpu()
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def encode_text(text: str, char2idx: dict[str, int]) -> tuple[np.ndarray, int]:
    ids = np.fromiter((char2idx.get(c, 0) for c in text), dtype=np.int32, count=len(text))
    return ids, int(np.count_nonzero(ids == 0))


def load_data(char2idx: dict[str, int]) -> dict[str, Any]:
    width = SEQ_LEN + 1
    train_end = TRAIN_SOURCE_START + TRAIN_WINDOWS * width
    read_end = max(train_end, VAL_SOURCE_END)
    with CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(read_end)
    if len(text) < read_end:
        raise GateError("corpus shorter than registered ranges")
    train_ids, train_oov = encode_text(text[TRAIN_SOURCE_START:train_end], char2idx)
    val_ids, val_oov = encode_text(text[VAL_SOURCE_START:VAL_SOURCE_END], char2idx)
    del text
    train_starts = np.arange(TRAIN_WINDOWS, dtype=np.int64) * width
    val_starts = np.random.default_rng(VAL_SEED).choice(
        len(val_ids) - width, size=VAL_WINDOWS, replace=False
    ).astype(np.int64)
    return {
        "train_ids": train_ids,
        "val_ids": val_ids,
        "train_starts": train_starts,
        "direct_starts": val_starts[:DIRECT_WINDOWS],
        "quality_starts": val_starts[DIRECT_WINDOWS:],
        "audit": {
            "train_source": [TRAIN_SOURCE_START, train_end],
            "validation_source": [VAL_SOURCE_START, VAL_SOURCE_END],
            "train_oov": train_oov,
            "validation_oov": val_oov,
            "train_direct_quality_overlap": 0,
            "direct_quality_overlap": 0,
            "train_starts_sha256": hashlib.sha256(train_starts.tobytes()).hexdigest(),
            "direct_starts_sha256": hashlib.sha256(val_starts[:DIRECT_WINDOWS].tobytes()).hexdigest(),
            "quality_starts_sha256": hashlib.sha256(val_starts[DIRECT_WINDOWS:].tobytes()).hexdigest(),
        },
    }


def pack(ids: np.ndarray, starts: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = np.arange(SEQ_LEN + 1, dtype=np.int64)
    rows = ids[starts[:, None] + offsets[None, :]]
    return (
        torch.as_tensor(rows[:, :-1], dtype=torch.long, device=device),
        torch.as_tensor(rows[:, 1:], dtype=torch.long, device=device),
    )


class NativeRelationMemory(nn.Module):
    """Relation reading is a native recurrent lane between two GLIM content layers."""

    def __init__(self, core: Any, frame_table: torch.Tensor) -> None:
        super().__init__()
        self.core = core
        self.base = core.GLIMBitWordLM(frame_table, dim=DIM, n_layers=2)
        self.parity_shadow = nn.Parameter(torch.full((DIM,), 1e-3))
        self.relation_layer = core.GLIMBitMeasureLayer(DIM)
        self.fusion = core.BitSliceLinear(2 * DIM, DIM)

    def _attention(self, first: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        length = first.size(1)
        query = self.core.fixed_word(first)
        signs = self.core.hard_sign(self.parity_shadow).view(1, 1, DIM)
        key = self.core.fixed_word(query * signs)
        score = torch.matmul(query.float(), key.transpose(1, 2).float()) / math.sqrt(DIM)
        allowed = torch.tril(
            torch.ones(length, length, dtype=torch.bool, device=first.device), diagonal=-1
        )
        masked = score.masked_fill(~allowed.view(1, length, length), -1e4)
        attention = torch.softmax(masked, dim=-1)
        active = (torch.arange(length, device=first.device) > 0).view(1, length, 1)
        attention = attention * active
        future_mass = attention.masked_select(
            torch.triu(torch.ones_like(allowed), diagonal=0).view(1, length, length)
        ).abs().sum()
        row_error = (attention[:, 1:].sum(-1) - 1).abs().max() if length > 1 else attention.sum()
        return attention, {
            "query": query,
            "key": key,
            "future_mass": future_mass,
            "row_sum_max_error": row_error,
        }

    @staticmethod
    def _successors(values: torch.Tensor) -> torch.Tensor:
        shifted = torch.zeros_like(values)
        shifted[:, :-1] = values[:, 1:]
        return shifted

    def forward(self, token_ids: torch.Tensor, mode: str = "main", return_internal: bool = False) -> Any:
        if mode not in {"main", "value_roll", "hidden_value"}:
            raise ValueError(mode)
        identity = self.base.encode_ids(token_ids)
        first = self.base.context_layers[0](identity, context_mode="full")
        attention, diagnostics = self._attention(first)
        if mode == "main":
            values = self._successors(identity)
        elif mode == "value_roll":
            values = self._successors(torch.roll(identity, shifts=1, dims=0))
        else:
            values = first
        message = self.core.fixed_word(torch.matmul(attention, values.float()))
        relation_state = self.relation_layer(message, context_mode="full")
        correction = self.fusion(torch.cat((first, relation_state), dim=-1))
        fused = self.core.fixed_word(first + 0.5 * correction)
        final = self.base.context_layers[1](fused, context_mode="full")
        logits = self.base.score_states(final)
        if return_internal:
            diagnostics = {**diagnostics, "message": message, "relation_state": relation_state}
            return logits, first, fused, final, diagnostics
        return logits


def clamp_latents(model: nn.Module) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.clamp_(-1.0, 1.0)


def make_native(core: Any, frame_table: torch.Tensor, state: dict[str, torch.Tensor], device: torch.device) -> NativeRelationMemory:
    torch.manual_seed(INIT_SEED)
    torch.cuda.manual_seed_all(INIT_SEED)
    model = NativeRelationMemory(core, frame_table).to(device)
    model.load_state_dict(state, strict=True)
    return model


def make_clean(core: Any, frame_table: torch.Tensor, state: dict[str, torch.Tensor], device: torch.device) -> nn.Module:
    torch.manual_seed(INIT_SEED)
    torch.cuda.manual_seed_all(INIT_SEED)
    model = core.GLIMBitWordLM(frame_table, dim=DIM, n_layers=2).to(device)
    model.load_state_dict(state, strict=True)
    return model


def training_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits[..., 1:].reshape(-1, logits.size(-1) - 1),
        y.reshape(-1) - 1,
        label_smoothing=0.10,
    )


def structural_self_test(
    core: Any,
    native_state: dict[str, torch.Tensor],
    frame_table: torch.Tensor,
    data: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    model = make_native(core, frame_table, native_state, device)
    model.train()
    x, y = pack(data["train_ids"], data["train_starts"][:BATCH_SIZE], device)
    shapes: dict[str, list[int]] = {}
    for mode in ("main", "value_roll", "hidden_value"):
        logits = model(x, mode)
        shapes[mode] = list(logits.shape)
        if logits.shape != (BATCH_SIZE, SEQ_LEN, frame_table.size(0)):
            raise GateError(f"actual-type shape mismatch: {mode}")
        if not bool(torch.isfinite(logits).all()):
            raise GateError(f"nonfinite actual-type output: {mode}")
    loss = training_loss(model(x, "main"), y)
    loss.backward()
    nonzero_grad = any(
        parameter.grad is not None and bool(torch.count_nonzero(parameter.grad))
        for parameter in model.parameters()
    )
    if not nonzero_grad:
        raise GateError("actual-type backward has no gradient")
    model.eval()
    with torch.no_grad():
        probe = x[:1].clone()
        changed = probe.clone()
        changed[:, 65:] = torch.roll(changed[:, 65:], shifts=1, dims=1)
        original_logits = model(probe, "main")[:, :65]
        changed_logits = model(changed, "main")[:, :65]
        future_change = float((original_logits - changed_logits).abs().max())
    del model
    torch.cuda.empty_cache()
    if future_change != 0.0:
        raise GateError(f"future leakage in actual-type self-test: {future_change}")
    return {
        "input_shape": list(x.shape),
        "target_shape": list(y.shape),
        "output_shapes": shapes,
        "dtype": str(next(iter(native_state.values())).dtype),
        "nonzero_backward": nonzero_grad,
        "future_mutation_prefix_max_error": future_change,
    }


def train_arm(
    arm: str,
    model: nn.Module,
    data: dict[str, Any],
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    mode = {"main": "main", "value_roll": "value_roll", "hidden_value": "hidden_value"}.get(arm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    initial_vector = torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters()])
    initial_sign = None
    if isinstance(model, NativeRelationMemory):
        initial_sign = (model.parity_shadow.detach() >= 0).cpu()
    rng = np.random.default_rng(ORDER_SEED)
    steps = seen = nonzero_batches = relation_nonzero_batches = 0
    history: list[dict[str, float]] = []
    model.train()
    for epoch in range(EPOCHS):
        order = rng.permutation(TRAIN_WINDOWS)
        losses: list[float] = []
        for offset in range(0, TRAIN_WINDOWS, BATCH_SIZE):
            if time.perf_counter() - started > DEADLINE_SECONDS:
                raise GateError(f"deadline exceeded while training {arm}")
            x, y = pack(data["train_ids"], data["train_starts"][order[offset:offset+BATCH_SIZE]], device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x) if mode is None else model(x, mode)
            loss = training_loss(logits, y)
            if not bool(torch.isfinite(loss)):
                raise GateError(f"nonfinite loss in {arm}")
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            if any(bool(torch.count_nonzero(g)) for g in grads):
                nonzero_batches += 1
            if isinstance(model, NativeRelationMemory):
                relation_parameters = [model.parity_shadow, *model.relation_layer.parameters(), *model.fusion.parameters()]
                if any(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in relation_parameters):
                    relation_nonzero_batches += 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            clamp_latents(model)
            losses.append(float(loss.detach()))
            steps += 1
            seen += int(y.numel())
        history.append({"epoch": epoch + 1, "mean_training_loss": float(np.mean(losses))})
    final_vector = torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters()])
    sign_flip = None
    if isinstance(model, NativeRelationMemory):
        sign_flip = float(((model.parity_shadow.detach() >= 0).cpu() != initial_sign).float().mean())
    return {
        "steps": steps,
        "seen_next_tokens": seen,
        "parameter_changed_fraction": float((final_vector != initial_vector).float().mean()),
        "parity_sign_flip_fraction": sign_flip,
        "nonzero_gradient_batches": nonzero_batches,
        "relation_nonzero_gradient_batches": relation_nonzero_batches if mode is not None else None,
        "nonfinite_parameters": int(sum(torch.count_nonzero(~p.detach().isfinite()).item() for p in model.parameters())),
        "history": history,
    }


@torch.no_grad()
def xnor_audit(model: NativeRelationMemory, data: dict[str, Any], device: torch.device, xnor: Any) -> dict[str, Any]:
    x, _ = pack(data["val_ids"], data["direct_starts"][:1], device)
    identity = model.base.encode_ids(x)
    first = model.base.context_layers[0](identity, context_mode="full")
    _, diag = model._attention(first)
    query = torch.round(diag["query"][0] * 8).to(torch.int64).cpu().numpy()
    key = torch.round(diag["key"][0] * 8).to(torch.int64).cpu().numpy()
    return xnor.packed_xnor_audit(query, key)


@torch.no_grad()
def activation_audit(
    models: dict[str, nn.Module], data: dict[str, Any], device: torch.device, started: float
) -> dict[str, Any]:
    for model in models.values():
        model.eval()
    message_diff = relation_diff = final_diff = 0
    same_argmax_roll = same_argmax_hidden = 0
    trained_argmax_roll = trained_argmax_hidden = 0
    total_state = total_token = 0
    future_mass = row_error = 0.0
    main_model: NativeRelationMemory = models["main"]  # type: ignore[assignment]
    for offset in range(0, DIRECT_WINDOWS, BATCH_SIZE):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise GateError("deadline exceeded during direct activation")
        starts = data["direct_starts"][offset:offset+BATCH_SIZE]
        x, _ = pack(data["val_ids"], starts, device)
        main = main_model(x, "main", True)
        same_roll = main_model(x, "value_roll", True)
        same_hidden = main_model(x, "hidden_value", True)
        control_logits = models["value_roll"](x, "value_roll")
        hidden_logits = models["hidden_value"](x, "hidden_value")
        logits, _, _, final, diag = main
        roll_logits, _, _, roll_final, roll_diag = same_roll
        hidden_same_logits = same_hidden[0]
        message_diff += int(torch.count_nonzero(diag["message"] != roll_diag["message"]))
        relation_diff += int(torch.count_nonzero(diag["relation_state"] != roll_diag["relation_state"]))
        final_diff += int(torch.count_nonzero(final != roll_final))
        same_argmax_roll += int(torch.count_nonzero(logits.argmax(-1) != roll_logits.argmax(-1)))
        same_argmax_hidden += int(torch.count_nonzero(logits.argmax(-1) != hidden_same_logits.argmax(-1)))
        trained_argmax_roll += int(torch.count_nonzero(logits.argmax(-1) != control_logits.argmax(-1)))
        trained_argmax_hidden += int(torch.count_nonzero(logits.argmax(-1) != hidden_logits.argmax(-1)))
        total_state += int(final.numel())
        total_token += int(logits.shape[0] * logits.shape[1])
        future_mass = max(future_mass, float(diag["future_mass"]))
        row_error = max(row_error, float(diag["row_sum_max_error"]))
    return {
        "same_model_message_owner_difference": message_diff / total_state,
        "same_model_relation_state_owner_difference": relation_diff / total_state,
        "same_model_final_state_owner_difference": final_diff / total_state,
        "same_model_argmax_owner_difference": same_argmax_roll / total_token,
        "same_model_argmax_hidden_difference": same_argmax_hidden / total_token,
        "trained_arm_argmax_owner_difference": trained_argmax_roll / total_token,
        "trained_arm_argmax_hidden_difference": trained_argmax_hidden / total_token,
        "future_attention_mass": future_mass,
        "attention_row_sum_max_error": row_error,
        "tested_states": total_state,
        "tested_tokens": total_token,
    }


def direct_gate(xnor: dict[str, Any], activation: dict[str, Any], training: dict[str, Any]) -> tuple[bool, list[str]]:
    checks = {
        "packed_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "causal_exact": activation["future_attention_mass"] == 0.0,
        "row_sum_exact": activation["attention_row_sum_max_error"] <= 1e-6,
        "message_owner_difference_ge_20pct": activation["same_model_message_owner_difference"] >= 0.20,
        "relation_state_owner_difference_ge_20pct": activation["same_model_relation_state_owner_difference"] >= 0.20,
        "final_state_owner_difference_ge_20pct": activation["same_model_final_state_owner_difference"] >= 0.20,
        "trained_owner_argmax_difference_ge_5pct": activation["trained_arm_argmax_owner_difference"] >= 0.05,
        "trained_hidden_argmax_difference_ge_5pct": activation["trained_arm_argmax_hidden_difference"] >= 0.05,
        "all_parameters_finite": all(v["nonfinite_parameters"] == 0 for v in training.values()),
        "all_arms_have_gradients": all(v["nonzero_gradient_batches"] > 0 for v in training.values()),
        "all_relation_arms_have_relation_gradients": all(
            training[a]["relation_nonzero_gradient_batches"] > 0
            for a in ("main", "value_roll", "hidden_value")
        ),
        "all_relation_signs_changed": all(
            training[a]["parity_sign_flip_fraction"] > 0
            for a in ("main", "value_roll", "hidden_value")
        ),
    }
    failures = [name for name, passed in checks.items() if not passed]
    return not failures, failures


@torch.no_grad()
def evaluate_quality(
    models: dict[str, nn.Module], data: dict[str, Any], device: torch.device, started: float
) -> dict[str, Any]:
    for model in models.values():
        model.eval()
    rows = {arm: [] for arm in models}
    correct = {arm: 0 for arm in models}
    tokens = 0
    modes = {"main": "main", "value_roll": "value_roll", "hidden_value": "hidden_value"}
    for offset in range(0, QUALITY_WINDOWS, BATCH_SIZE):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise GateError("deadline exceeded during quality")
        x, y = pack(data["val_ids"], data["quality_starts"][offset:offset+BATCH_SIZE], device)
        for arm, model in models.items():
            logits = model(x) if arm == "clean" else model(x, modes[arm])
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none"
            ).view(y.shape) / math.log(2.0)
            rows[arm].extend(loss.mean(-1).cpu().tolist())
            correct[arm] += int(torch.count_nonzero(logits.argmax(-1) == y))
        tokens += int(y.numel())
    arrays = {arm: np.asarray(value, dtype=np.float64) for arm, value in rows.items()}
    arms = {
        arm: {"bpc": float(value.mean()), "accuracy": correct[arm] / tokens}
        for arm, value in arrays.items()
    }
    comparisons: dict[str, Any] = {}
    for add, baseline in enumerate(("clean", "value_roll", "hidden_value")):
        delta = arrays["main"] - arrays[baseline]
        rng = np.random.default_rng(BOOTSTRAP_SEED + add)
        index = rng.integers(0, len(delta), size=(BOOTSTRAP_REPS, len(delta)))
        boot = delta[index].mean(axis=1)
        wins = int(np.sum(delta < 0))
        losses = int(np.sum(delta > 0))
        comparisons[baseline] = {
            "gain_bpc": arms[baseline]["bpc"] - arms["main"]["bpc"],
            "wins": wins,
            "losses": losses,
            "ties": int(len(delta) - wins - losses),
            "net_win_fraction": (wins - losses) / len(delta),
            "bootstrap_95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        }
    gates = {
        f"main_beats_{baseline}_by_001": comparisons[baseline]["gain_bpc"] >= 0.01
        for baseline in comparisons
    }
    gates.update({
        f"main_{baseline}_net_win_ge_10pct": comparisons[baseline]["net_win_fraction"] >= 0.10
        for baseline in comparisons
    })
    gates.update({
        f"main_{baseline}_bootstrap_upper_lt_0": comparisons[baseline]["bootstrap_95"][1] < 0
        for baseline in comparisons
    })
    gates["main_accuracy_noninferior_clean"] = arms["main"]["accuracy"] >= arms["clean"]["accuracy"]
    return {
        "tokens": tokens,
        "arms": arms,
        "comparisons": comparisons,
        "gates": gates,
        "quality_gate_pass": all(gates.values()),
    }


def run(self_test_only: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise GateError("493P requires CUDA")
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise GateError("checkpoint hash mismatch")
    if not CORPUS.exists():
        raise GateError(f"missing corpus: {CORPUS}")
    device = torch.device("cuda")
    core = import_file(CORE_PATH, "glim3_493p_core")
    xnor_module = import_file(XNOR_PATH, "glim3_493p_xnor")
    core.DEVICE = device
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    char2idx = payload["char2idx"]
    idx2char = {index: char for char, index in char2idx.items()}
    frame_table = core.build_frame_table(idx2char)
    if frame_table.shape != (2561, 58):
        raise GateError(f"frame table shape mismatch: {tuple(frame_table.shape)}")
    data = load_data(char2idx)
    if data["audit"]["train_oov"] or data["audit"]["validation_oov"]:
        raise GateError("OOV in registered data")

    torch.manual_seed(INIT_SEED)
    torch.cuda.manual_seed_all(INIT_SEED)
    template = NativeRelationMemory(core, frame_table)
    native_state = copy.deepcopy(template.state_dict())
    clean_state = copy.deepcopy(template.base.state_dict())
    native_digest = tensor_digest(native_state)
    clean_digest = tensor_digest(clean_state)
    del template

    preflight = structural_self_test(core, native_state, frame_table, data, device)
    if self_test_only:
        result = {
            "verdict": "GLIM3_493P_ACTUAL_TYPE_SELF_TEST_PASS",
            "code_version": CODE_VERSION,
            "preflight": preflight,
            "elapsed_seconds": time.perf_counter() - started,
        }
        atomic_json(OUTPUT.with_name("glim3_493p_self_test.json"), result)
        return result

    models: dict[str, nn.Module] = {
        arm: make_native(core, frame_table, native_state, device)
        for arm in ("main", "value_roll", "hidden_value")
    }
    models["clean"] = make_clean(core, frame_table, clean_state, device)
    initial_hashes = {arm: tensor_digest(model.state_dict()) for arm, model in models.items()}
    initial_native_equal = all(initial_hashes[a] == native_digest for a in ("main", "value_roll", "hidden_value"))
    initial_clean_equal = initial_hashes["clean"] == clean_digest
    common_base_equal = all(
        tensor_digest(models[a].base.state_dict()) == clean_digest  # type: ignore[attr-defined]
        for a in ("main", "value_roll", "hidden_value")
    )
    if not (initial_native_equal and initial_clean_equal and common_base_equal):
        raise GateError("initialization equality failed")

    training = {
        arm: train_arm(arm, models[arm], data, device, started)
        for arm in ("main", "value_roll", "hidden_value", "clean")
    }
    xnor = xnor_audit(models["main"], data, device, xnor_module)  # type: ignore[arg-type]
    activation = activation_audit(models, data, device, started)
    direct_pass, direct_failures = direct_gate(xnor, activation, training)
    quality = evaluate_quality(models, data, device, started) if direct_pass else None
    if not direct_pass:
        verdict = "GLIM3_493P_NO_SCORE_STOP_NATIVE_RELATION_MEMORY"
    elif quality is not None and quality["quality_gate_pass"]:
        verdict = "GLIM3_493P_QUALITY_PASS_NEEDS_512_PROMOTION"
    else:
        verdict = "GLIM3_493P_QUALITY_FAIL_CLOSE_NATIVE_RELATION_MEMORY"
    elapsed = time.perf_counter() - started
    result = {
        "verdict": verdict,
        "code_version": CODE_VERSION,
        "device": torch.cuda.get_device_name(0),
        "elapsed_seconds": elapsed,
        "configuration": {
            "dim": DIM,
            "sequence_length": SEQ_LEN,
            "train_windows": TRAIN_WINDOWS,
            "direct_windows": DIRECT_WINDOWS,
            "quality_windows": QUALITY_WINDOWS,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LR,
            "weight_decay": WEIGHT_DECAY,
            "natural_next_character_only": True,
            "human_semantic_labels": False,
            "external_models_weights_embeddings": False,
            "relation_q3": True,
            "relation_score_packed_xnor_equivalent": True,
            "relation_native_from_initialization": True,
            "relation_helper_at_output": False,
        },
        "cost": {
            "unique_natural_characters": TRAIN_WINDOWS * (SEQ_LEN + 1) + VAL_WINDOWS * (SEQ_LEN + 1),
            "next_tokens_per_arm": TRAIN_WINDOWS * SEQ_LEN * EPOCHS,
            "total_training_next_tokens": sum(v["seen_next_tokens"] for v in training.values()),
            "under_one_percent_of_50m_unique": (TRAIN_WINDOWS + VAL_WINDOWS) * (SEQ_LEN + 1) < 500_000,
            "tool_process_runs": 1,
            "agents": 1,
            "context_compactions_this_branch": 0,
        },
        "data": data["audit"],
        "preflight": preflight,
        "initialization": {
            "native_relation_arms_equal": initial_native_equal,
            "clean_equal": initial_clean_equal,
            "common_base_equal_all_arms": common_base_equal,
            "native_parameter_count": sum(p.numel() for p in models["main"].parameters()),
            "clean_parameter_count": sum(p.numel() for p in models["clean"].parameters()),
        },
        "training": training,
        "xnor": xnor,
        "activation": activation,
        "direct_gate_pass": direct_pass,
        "direct_gate_failures": direct_failures,
        "quality": quality,
        "budget_le_600_seconds": elapsed <= DEADLINE_SECONDS,
        "asset_hashes": {
            "checkpoint": sha256_file(CHECKPOINT),
            "core": sha256_file(CORE_PATH),
            "xnor_auditor": sha256_file(XNOR_PATH),
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
        },
        "claim_boundary": "same-origin dim64 native relation-memory screen; no 100M, generation, no-BP, or fully-packed promotion claim",
    }
    atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    print(result["verdict"])


if __name__ == "__main__":
    main()
