#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 437P: jointly learned binary past-address selection inside state formation."""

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
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
CARD = ROOT / "GLIM3_437P_공동학습_XNOR_단일관계기억_CARD.md"
OUTPUT = ROOT / "_glim3_437p_local" / "glim3_437p_results.json"
CORPUS = Path(os.environ.get("GLIM_CORPUS_PATH", r"D:\COPURS_말뭉치\korean_corpus.txt"))

CODE_VERSION = "GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE_V1"
EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
SEQ_LEN = 64
TRAIN_WINDOWS = 512
VAL_WINDOWS = 256
TRAIN_SOURCE_START = 100_263_168
VAL_SOURCE_START = 45_000_000
VAL_SOURCE_END = 50_000_000
VAL_SEED = 437_201
ORDER_SEED = 437_101
INIT_SEED = 437_301
BOOTSTRAP_SEED = 437_701
BOOTSTRAP_REPS = 5_000
BATCH_SIZE = 16
EPOCHS = 4
LR = 8e-4
WEIGHT_DECAY = 0.01
DIM = 64
HEADS = 2
HEAD_DIM = 16
RELATION_DIM = HEADS * HEAD_DIM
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


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def tensor_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in state.items():
        digest.update(name.encode("utf-8"))
        tensor = value.detach().contiguous().cpu()
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


class HardOneHotSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, soft: torch.Tensor) -> torch.Tensor:
        index = soft.argmax(dim=-1, keepdim=True)
        return torch.zeros_like(soft).scatter_(-1, index, 1.0)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        return (gradient,)


class JointBinaryRelation(nn.Module):
    """Binary Q/K/V and a one-hot causal relation; soft values exist only in backward."""

    def __init__(self, core: Any, dim: int) -> None:
        super().__init__()
        self.core = core
        self.dim = dim
        self.query_shadow = nn.Parameter(torch.empty(RELATION_DIM, dim))
        self.key_shadow = nn.Parameter(torch.empty(RELATION_DIM, dim))
        self.value_shadow = nn.Parameter(torch.empty(RELATION_DIM, dim))
        bound = 1.0 / math.sqrt(dim)
        nn.init.uniform_(self.query_shadow, -bound, bound)
        nn.init.uniform_(self.key_shadow, -bound, bound)
        nn.init.uniform_(self.value_shadow, -bound, bound)
        self.output = core.BitSliceLinear(RELATION_DIM, dim)
        # Exactly one of the eight Q3 gate levels is active at initialization.
        self.gate_shadow = nn.Parameter(torch.full((dim,), -3.4))

    def _project(self, states: torch.Tensor, shadow: torch.Tensor) -> torch.Tensor:
        weights = self.core.hard_sign(shadow)
        projected = F.linear(self.core.fixed_word(states), weights)
        projected = projected / self.core.power_of_two_divisor(self.dim)
        binary = self.core.hard_sign(projected)
        shape = (states.size(0), states.size(1), HEADS, HEAD_DIM)
        return binary.view(shape).transpose(1, 2)

    def binary_qkv(
        self, states: torch.Tensor, value_ownership_control: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        value_source = (
            torch.roll(states, shifts=1, dims=0)
            if value_ownership_control
            else states
        )
        return (
            self._project(states, self.query_shadow),
            self._project(states, self.key_shadow),
            self._project(value_source, self.value_shadow),
        )

    def forward(
        self, states: torch.Tensor, value_ownership_control: bool
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch, length, _ = states.shape
        query, key, value = self.binary_qkv(states, value_ownership_control)
        score = torch.matmul(query, key.transpose(-2, -1)) / HEAD_DIM
        allowed = torch.tril(
            torch.ones(length, length, dtype=torch.bool, device=states.device),
            diagonal=-1,
        )
        masked = score.masked_fill(~allowed.view(1, 1, length, length), -1e4)
        masked[:, :, 0, :] = 0.0
        soft = torch.softmax(masked.float(), dim=-1).to(score.dtype)
        relation = HardOneHotSTE.apply(soft)
        relation[:, :, 0, :] = 0.0
        mixed = torch.matmul(relation, value)
        mixed = mixed.transpose(1, 2).reshape(batch, length, RELATION_DIM)
        relation_word = self.output(mixed)
        gate = self.core.importance_word(self.gate_shadow) / 7.0
        corrected = self.core.fixed_word(states + 0.5 * gate * relation_word)
        has_past = max(length - 1, 0) * batch * HEADS
        selected = relation[:, :, 1:, :].sum() if length > 1 else relation.sum() * 0
        return corrected, {
            "relation": relation,
            "relation_word": relation_word,
            "gate": gate,
            "selected_fraction": selected / max(has_past, 1),
            "mid_state_change": (corrected != states).float().mean(),
            "finite": torch.isfinite(corrected).all() & torch.isfinite(score).all(),
        }


class JointGLIM(nn.Module):
    def __init__(self, core: Any, frame_table: torch.Tensor) -> None:
        super().__init__()
        self.core = core
        self.base = core.GLIMBitWordLM(frame_table, dim=DIM, n_layers=2)
        self.relation = JointBinaryRelation(core, DIM)

    def forward(
        self,
        token_ids: torch.Tensor,
        relation_enabled: bool,
        value_ownership_control: bool = False,
        return_internal: bool = False,
    ) -> Any:
        identity = self.base.encode_ids(token_ids)
        first = self.base.context_layers[0](identity, context_mode="full")
        if relation_enabled:
            middle, diagnostics = self.relation(first, value_ownership_control)
        else:
            middle = first
            diagnostics = {
                "relation": None,
                "relation_word": torch.zeros_like(first),
                "gate": torch.zeros(DIM, device=first.device),
                "selected_fraction": torch.zeros((), device=first.device),
                "mid_state_change": torch.zeros((), device=first.device),
                "finite": torch.isfinite(first).all(),
            }
        final = self.base.context_layers[1](middle, context_mode="full")
        logits = self.base.score_states(final)
        if return_internal:
            return logits, first, middle, final, diagnostics
        return logits


def encode_text(text: str, char2idx: dict[str, int]) -> tuple[np.ndarray, int]:
    values = np.fromiter(
        (char2idx.get(char, 0) for char in text), dtype=np.int32, count=len(text)
    )
    return values, int(np.sum(values == 0))


def load_data(
    char2idx: dict[str, int], train_windows: int, val_windows: int, seq_len: int
) -> dict[str, Any]:
    window_chars = seq_len + 1
    train_end = TRAIN_SOURCE_START + train_windows * window_chars
    read_end = max(train_end, VAL_SOURCE_END)
    with CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(read_end)
    if len(text) < read_end:
        raise GateError("corpus is shorter than the registered source regions")
    train_text = text[TRAIN_SOURCE_START:train_end]
    val_text = text[VAL_SOURCE_START:VAL_SOURCE_END]
    del text
    train_ids, train_oov = encode_text(train_text, char2idx)
    val_ids, val_oov = encode_text(val_text, char2idx)
    train_starts = np.arange(train_windows, dtype=np.int64) * window_chars
    val_starts = np.random.default_rng(VAL_SEED).choice(
        len(val_ids) - window_chars, size=val_windows, replace=False
    ).astype(np.int64)
    return {
        "train_ids": train_ids,
        "val_ids": val_ids,
        "train_starts": train_starts,
        "val_starts": val_starts,
        "audit": {
            "train_source": [TRAIN_SOURCE_START, train_end],
            "validation_source": [VAL_SOURCE_START, VAL_SOURCE_END],
            "train_windows": train_windows,
            "validation_windows": val_windows,
            "train_oov": train_oov,
            "validation_oov": val_oov,
            "train_validation_overlap": 0,
            "train_starts_sha256": hashlib.sha256(train_starts.tobytes()).hexdigest(),
            "validation_starts_sha256": hashlib.sha256(val_starts.tobytes()).hexdigest(),
        },
    }


def pack(
    ids: np.ndarray, starts: np.ndarray, seq_len: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = np.arange(seq_len + 1, dtype=np.int64)
    rows = ids[starts[:, None] + offsets[None, :]]
    return (
        torch.as_tensor(rows[:, :-1], dtype=torch.long, device=device),
        torch.as_tensor(rows[:, 1:], dtype=torch.long, device=device),
    )


def relation_signs(model: JointGLIM) -> dict[str, torch.Tensor]:
    return {
        name: (getattr(model.relation, name).detach() >= 0).cpu()
        for name in ("query_shadow", "key_shadow", "value_shadow")
    }


def clamp_latents(model: JointGLIM) -> None:
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("gate_shadow"):
                parameter.clamp_(-4.0, 4.0)
            else:
                parameter.clamp_(-1.0, 1.0)


def make_model(
    core: Any,
    frame_table: torch.Tensor,
    initial_state: dict[str, torch.Tensor],
    device: torch.device,
) -> JointGLIM:
    torch.manual_seed(INIT_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(INIT_SEED)
    model = JointGLIM(core, frame_table).to(device)
    model.load_state_dict(initial_state, strict=True)
    return model


def train_arm(
    arm: str,
    model: JointGLIM,
    data: dict[str, Any],
    seq_len: int,
    epochs: int,
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    relation_enabled = arm != "anchor"
    ownership_control = arm == "control"
    initial_vector = torch.cat(
        [value.detach().reshape(-1).cpu() for value in model.parameters()]
    )
    initial_sign = relation_signs(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    order_rng = np.random.default_rng(ORDER_SEED)
    history: list[dict[str, float]] = []
    steps = seen = 0
    model.train()
    for epoch in range(epochs):
        order = order_rng.permutation(len(data["train_starts"]))
        loss_sum = 0.0
        batches = 0
        for offset in range(0, len(order), BATCH_SIZE):
            if time.perf_counter() - started > DEADLINE_SECONDS:
                raise GateError(f"deadline exceeded while training {arm}")
            chosen = order[offset : offset + BATCH_SIZE]
            starts = data["train_starts"][chosen]
            x, y = pack(data["train_ids"], starts, seq_len, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, relation_enabled, ownership_control)
            loss = F.cross_entropy(
                logits[..., 1:].reshape(-1, logits.size(-1) - 1),
                y.reshape(-1) - 1,
                label_smoothing=0.10,
            )
            if not torch.isfinite(loss):
                raise GateError(f"nonfinite training loss in {arm}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            clamp_latents(model)
            loss_sum += float(loss.detach())
            batches += 1
            steps += 1
            seen += int(y.numel())
        history.append({
            "epoch": epoch + 1,
            "mean_training_loss": loss_sum / max(batches, 1),
        })
    final_vector = torch.cat(
        [value.detach().reshape(-1).cpu() for value in model.parameters()]
    )
    final_sign = relation_signs(model)
    return {
        "steps": steps,
        "seen_next_tokens": seen,
        "parameter_changed_fraction": float((final_vector != initial_vector).float().mean()),
        "relation_sign_flip_fraction": float(torch.stack([
            (final_sign[name] != initial_sign[name]).float().mean()
            for name in initial_sign
        ]).mean()),
        "nonfinite_parameters": int(sum(
            torch.count_nonzero(~parameter.detach().isfinite()).item()
            for parameter in model.parameters()
        )),
        "history": history,
    }


@torch.no_grad()
def xnor_audit(
    model: JointGLIM, data: dict[str, Any], seq_len: int, device: torch.device
) -> dict[str, int]:
    x, _ = pack(data["val_ids"], data["val_starts"][:2], seq_len, device)
    identity = model.base.encode_ids(x)
    first = model.base.context_layers[0](identity, context_mode="full")
    query, key, _ = model.relation.binary_qkv(first, False)
    dot = torch.matmul(query, key.transpose(-2, -1)).round().to(torch.int64)
    matches = (query.unsqueeze(-2) == key.unsqueeze(-3)).sum(-1).to(torch.int64)
    rebuilt = 2 * matches - HEAD_DIM
    return {
        "qk_dot_xnor_mismatches": int(torch.count_nonzero(dot != rebuilt)),
        "tested_scores": int(dot.numel()),
    }


@torch.no_grad()
def activation_audit(
    models: dict[str, JointGLIM],
    data: dict[str, Any],
    seq_len: int,
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    for model in models.values():
        model.eval()
    selected_sum = gate_sum = mid_change_sum = 0.0
    final_main_control = final_main_anchor = 0
    argmax_main_control = argmax_main_anchor = 0
    state_count = token_count = batches = 0
    for offset in range(0, len(data["val_starts"]), BATCH_SIZE):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise GateError("deadline exceeded in activation audit")
        starts = data["val_starts"][offset : offset + BATCH_SIZE]
        x, _ = pack(data["val_ids"], starts, seq_len, device)
        main = models["main"](x, True, False, True)
        control = models["control"](x, True, True, True)
        anchor = models["anchor"](x, False, False, True)
        main_logits, _, _, main_final, diag = main
        control_logits, _, _, control_final, _ = control
        anchor_logits, _, _, anchor_final, _ = anchor
        if not bool(diag["finite"]):
            raise GateError("nonfinite relation activation")
        selected_sum += float(diag["selected_fraction"])
        gate_sum += float((diag["gate"] > 0).float().mean())
        mid_change_sum += float(diag["mid_state_change"])
        final_main_control += int(torch.count_nonzero(main_final != control_final))
        final_main_anchor += int(torch.count_nonzero(main_final != anchor_final))
        argmax_main_control += int(torch.count_nonzero(
            main_logits.argmax(-1) != control_logits.argmax(-1)
        ))
        argmax_main_anchor += int(torch.count_nonzero(
            main_logits.argmax(-1) != anchor_logits.argmax(-1)
        ))
        state_count += int(main_final.numel())
        token_count += int(main_logits.shape[0] * main_logits.shape[1])
        batches += 1
    result = {
        "selected_one_fraction": selected_sum / max(batches, 1),
        "nonzero_gate_channel_fraction": gate_sum / max(batches, 1),
        "mid_q3_state_change_fraction": mid_change_sum / max(batches, 1),
        "main_control_final_q3_difference_fraction": final_main_control / max(state_count, 1),
        "main_anchor_final_q3_difference_fraction": final_main_anchor / max(state_count, 1),
        "main_control_argmax_difference_fraction": argmax_main_control / max(token_count, 1),
        "main_anchor_argmax_difference_fraction": argmax_main_anchor / max(token_count, 1),
    }
    return result


def direct_gate(
    activation: dict[str, Any], xnor: dict[str, int], training: dict[str, Any]
) -> tuple[bool, list[str]]:
    failures: list[str] = []
    checks = {
        "xnor_exact": xnor["qk_dot_xnor_mismatches"] == 0,
        "one_selected": abs(activation["selected_one_fraction"] - 1.0) <= 1e-7,
        "gate_active": activation["nonzero_gate_channel_fraction"] >= 0.05,
        "middle_changes": activation["mid_q3_state_change_fraction"] >= 0.05,
        "ownership_changes_state": activation["main_control_final_q3_difference_fraction"] >= 0.05,
        "main_changes_argmax": activation["main_anchor_argmax_difference_fraction"] >= 0.05,
        "ownership_changes_argmax": activation["main_control_argmax_difference_fraction"] >= 0.05,
        "relation_signs_learn": training["main"]["relation_sign_flip_fraction"] > 0,
    }
    failures.extend(name for name, passed in checks.items() if not passed)
    return not failures, failures


@torch.no_grad()
def evaluate_quality(
    models: dict[str, JointGLIM],
    data: dict[str, Any],
    seq_len: int,
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    per_arm: dict[str, dict[str, Any]] = {}
    settings = {"main": (True, False), "control": (True, True), "anchor": (False, False)}
    for arm, (enabled, ownership) in settings.items():
        model = models[arm].eval()
        window_bpc: list[np.ndarray] = []
        window_accuracy: list[np.ndarray] = []
        for offset in range(0, len(data["val_starts"]), BATCH_SIZE):
            if time.perf_counter() - started > DEADLINE_SECONDS:
                raise GateError("deadline exceeded while opening quality")
            starts = data["val_starts"][offset : offset + BATCH_SIZE]
            x, y = pack(data["val_ids"], starts, seq_len, device)
            logits = model(x, enabled, ownership)
            losses = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none"
            ).view(y.shape)
            window_bpc.append((losses.mean(1) / math.log(2.0)).cpu().numpy())
            window_accuracy.append((logits.argmax(-1) == y).float().mean(1).cpu().numpy())
        bpc = np.concatenate(window_bpc).astype(np.float64)
        accuracy = np.concatenate(window_accuracy).astype(np.float64)
        per_arm[arm] = {
            "bpc": float(bpc.mean()),
            "accuracy": float(accuracy.mean()),
            "window_bpc": bpc,
            "window_accuracy": accuracy,
        }

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(per_arm["main"]["window_bpc"])
    indices = rng.integers(0, n, size=(BOOTSTRAP_REPS, n))
    comparisons: dict[str, Any] = {}
    for other in ("anchor", "control"):
        difference = per_arm["main"]["window_bpc"] - per_arm[other]["window_bpc"]
        bootstrap = difference[indices].mean(axis=1)
        wins = float(np.mean(difference < 0))
        losses = float(np.mean(difference > 0))
        comparisons[other] = {
            "mean_bpc_difference": float(difference.mean()),
            "bpc_improvement": float(-difference.mean()),
            "window_net_win_percentage_points": 100.0 * (wins - losses),
            "bootstrap_95_interval": [
                float(np.quantile(bootstrap, 0.025)),
                float(np.quantile(bootstrap, 0.975)),
            ],
        }
    serializable_arms = {
        arm: {
            "bpc": values["bpc"],
            "accuracy": values["accuracy"],
        }
        for arm, values in per_arm.items()
    }
    quality_pass = all(
        comparisons[other]["bpc_improvement"] >= 0.01
        and per_arm["main"]["accuracy"] >= per_arm[other]["accuracy"]
        and comparisons[other]["window_net_win_percentage_points"] >= 10.0
        and comparisons[other]["bootstrap_95_interval"][1] < 0.0
        for other in ("anchor", "control")
    )
    return {
        "arms": serializable_arms,
        "comparisons": comparisons,
        "quality_gate_pass": bool(quality_pass),
    }


def run(self_test: bool) -> dict[str, Any]:
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise GateError("437P requires CUDA")
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise GateError("checkpoint hash mismatch")
    if not CORPUS.exists():
        raise GateError(f"missing corpus: {CORPUS}")
    device = torch.device("cuda")
    core = import_file(CORE_PATH, "glim3_437_core")
    core.DEVICE = device
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    char2idx = payload["char2idx"]
    idx2char = {index: char for char, index in char2idx.items()}
    frame_table = core.build_frame_table(idx2char)
    if frame_table.shape != (2561, 58):
        raise GateError(f"unexpected GLIM frame table shape: {tuple(frame_table.shape)}")

    train_windows = 4 if self_test else TRAIN_WINDOWS
    val_windows = 4 if self_test else VAL_WINDOWS
    seq_len = 8 if self_test else SEQ_LEN
    epochs = 1 if self_test else EPOCHS
    data = load_data(char2idx, train_windows, val_windows, seq_len)
    if data["audit"]["train_oov"] or data["audit"]["validation_oov"]:
        raise GateError("OOV found in registered source regions")

    torch.manual_seed(INIT_SEED)
    torch.cuda.manual_seed_all(INIT_SEED)
    template = JointGLIM(core, frame_table)
    initial_state = copy.deepcopy(template.state_dict())
    initial_digest = tensor_digest(initial_state)
    del template

    models = {
        arm: make_model(core, frame_table, initial_state, device)
        for arm in ("main", "control", "anchor")
    }
    equality = {
        arm: tensor_digest(models[arm].state_dict()) == initial_digest
        for arm in models
    }
    if not all(equality.values()):
        raise GateError("initial state equality failed")

    training: dict[str, Any] = {}
    for arm in ("main", "control", "anchor"):
        training[arm] = train_arm(
            arm, models[arm], data, seq_len, epochs, device, started
        )
    if self_test:
        xnor = xnor_audit(models["main"], data, seq_len, device)
        result = {
            "verdict": "GLIM3_437P_SELF_TEST_PASS",
            "code_version": CODE_VERSION,
            "xnor": xnor,
            "training": training,
            "initial_state_equal": equality,
            "elapsed_seconds": time.perf_counter() - started,
        }
        atomic_json(OUTPUT.with_name("glim3_437p_self_test.json"), result)
        return result

    xnor = xnor_audit(models["main"], data, seq_len, device)
    activation = activation_audit(models, data, seq_len, device, started)
    direct_pass, direct_failures = direct_gate(activation, xnor, training)
    quality = None
    if direct_pass:
        quality = evaluate_quality(models, data, seq_len, device, started)
        verdict = (
            "GLIM3_437P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT"
            if quality["quality_gate_pass"]
            else "GLIM3_437P_QUALITY_FAIL"
        )
    else:
        verdict = "GLIM3_437P_NO_SCORE_STOP"
    elapsed = time.perf_counter() - started
    result = {
        "verdict": verdict,
        "code_version": CODE_VERSION,
        "configuration": {
            "dim": DIM,
            "glim_layers": 2,
            "heads": HEADS,
            "head_dim": HEAD_DIM,
            "sequence_length": SEQ_LEN,
            "train_windows": TRAIN_WINDOWS,
            "validation_windows": VAL_WINDOWS,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LR,
            "weight_decay": WEIGHT_DECAY,
            "natural_next_character_only": True,
            "human_semantic_labels": False,
            "external_models_weights_embeddings": False,
            "target_visible_to_relation_selector": False,
            "forward_relation_binary_01": True,
            "qkv_binary_pm1": True,
            "state_q3": True,
            "training_only_soft_surrogate_gradient": True,
        },
        "data": data["audit"],
        "input_gate": {
            "frame_table_shape": list(frame_table.shape),
            "initial_state_equal": equality,
            "unique_next_tokens_per_arm": TRAIN_WINDOWS * SEQ_LEN,
            "total_exposed_next_tokens": sum(
                training[arm]["seen_next_tokens"] for arm in training
            ),
            "under_one_million": sum(
                training[arm]["seen_next_tokens"] for arm in training
            ) < 1_000_000,
        },
        "training": training,
        "xnor": xnor,
        "activation": activation,
        "direct_gate_pass": direct_pass,
        "direct_gate_failures": direct_failures,
        "quality": quality,
        "elapsed_seconds": elapsed,
        "budget_le_600_seconds": elapsed <= DEADLINE_SECONDS,
        "asset_hashes": {
            "checkpoint": sha256_file(CHECKPOINT),
            "core": sha256_file(CORE_PATH),
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
        },
        "claim_boundary": (
            "same-origin dim64 two-layer GLIM58/Q3 primary screen; no official "
            "58/66/38 or quality-improvement claim before independent split"
        ),
    }
    atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_437P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("공동학습 이진관계 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
