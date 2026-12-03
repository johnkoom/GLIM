#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM100: add one learned packed-Q3 successor memory to frozen GLIM1 RWKV."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

import GLIM3_432P_CAUSAL_STATE_ATTENTION_QUALITY_GATE as G432
import GLIM3_489A_Q3_XNOR_SIGN_RELATION_INDEPENDENT as G489
import GLIM3_XNOR_01_490_SIGN_RELATION_STREAMING_GENERATION as G490
import GLIM_50_COLAB as G50


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM_100_RWKV_Q3_CONTENT_MEMORY_DIRECT_CARD.md"
CHECKPOINT = ROOT / "glim_50_finite_role_replay_2g_ep1.pt"
OUT_DIR = ROOT / "_glim_100_local"
PREFLIGHT = OUT_DIR / "glim_100_preflight.json"
RESULTS = OUT_DIR / "glim_100_results.json"

CODE_VERSION = "GLIM_100_RWKV_Q3_CONTENT_MEMORY_DIRECT_V1"
EXPECTED_CHECKPOINT = "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3"
SEQ_LEN = 256
WINDOW_CHARS = 257
BATCH_SIZE = 8
TRAIN_WINDOWS = 64
VAL_WINDOWS = 64
TRAIN_SOURCE_START = 110_000_000
VAL_SOURCE_START = 55_000_000
VAL_SOURCE_END = 60_000_000
VAL_SEED = 100_201
ORDER_SEED = 100_101
INIT_SEED = 100_301
BOOTSTRAP_SEED = 100_701
BOOTSTRAP_REPS = 5_000
EPOCHS = 4
LR = 0.02
MIX = 1.0 / 8.0
HOLDOUT_COUNT = 12
DEADLINE_SECONDS = 600.0
PROMPTS = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "옛날 어느 작은 마을에",
)
GENERATION_STEPS = 48


class DirectError(RuntimeError):
    pass


class HardSignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, shadow: torch.Tensor) -> torch.Tensor:
        return torch.where(shadow >= 0, torch.ones_like(shadow), -torch.ones_like(shadow))

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        return (gradient,)


class Q3Relation(nn.Module):
    def __init__(self, width: int = 512) -> None:
        super().__init__()
        self.shadow = nn.Parameter(torch.full((width,), 1e-3))

    def signs(self) -> torch.Tensor:
        return HardSignSTE.apply(self.shadow)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def configure_float32() -> None:
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def skip_characters(handle: Any, count: int) -> None:
    remaining = count
    while remaining:
        block = handle.read(min(1_000_000, remaining))
        if not block:
            raise DirectError("corpus ended while skipping")
        remaining -= len(block)


def encode_text(text: str, char_to_id: dict[str, int]) -> np.ndarray:
    return np.fromiter((char_to_id.get(character, 0) for character in text), dtype=np.int32, count=len(text))


def choose_nonoverlap(length: int, count: int, seed: int) -> np.ndarray:
    candidates = np.random.default_rng(seed).choice(length - WINDOW_CHARS, size=4096, replace=False)
    selected: list[int] = []
    for value in candidates.tolist():
        if selected and np.min(np.abs(np.asarray(selected) - value)) < WINDOW_CHARS:
            continue
        selected.append(int(value))
        if len(selected) == count:
            break
    if len(selected) != count:
        raise DirectError("could not build non-overlapping validation windows")
    return np.asarray(selected, dtype=np.int64)


def load_data(vocab_chars: str) -> dict[str, Any]:
    train_characters = TRAIN_WINDOWS * WINDOW_CHARS
    with G432.CORPUS.open("r", encoding="utf-8") as handle:
        skip_characters(handle, VAL_SOURCE_START)
        val_text = handle.read(VAL_SOURCE_END - VAL_SOURCE_START)
        skip_characters(handle, TRAIN_SOURCE_START - VAL_SOURCE_END)
        train_text = handle.read(train_characters)
    if len(val_text) != VAL_SOURCE_END - VAL_SOURCE_START or len(train_text) != train_characters:
        raise DirectError("registered corpus slices are incomplete")
    char_to_id = {character: index + 1 for index, character in enumerate(vocab_chars)}
    train_ids = encode_text(train_text, char_to_id)
    val_ids = encode_text(val_text, char_to_id)
    train_starts = np.arange(TRAIN_WINDOWS, dtype=np.int64) * WINDOW_CHARS
    val_starts = choose_nonoverlap(len(val_ids), VAL_WINDOWS, VAL_SEED)
    return {
        "train_ids": train_ids,
        "val_ids": val_ids,
        "train_starts": train_starts,
        "val_starts": val_starts,
        "char_to_id": char_to_id,
        "id_to_char": {value: key for key, value in char_to_id.items()},
        "audit": {
            "train_source": [TRAIN_SOURCE_START, TRAIN_SOURCE_START + train_characters],
            "validation_source": [VAL_SOURCE_START, VAL_SOURCE_END],
            "unique_source_characters": train_characters + (VAL_SOURCE_END - VAL_SOURCE_START),
            "train_starts_sha256": hashlib.sha256(train_starts.tobytes()).hexdigest(),
            "validation_starts_sha256": hashlib.sha256(val_starts.tobytes()).hexdigest(),
            "train_oov": int(np.count_nonzero(train_ids == 0)),
            "validation_oov": int(np.count_nonzero(val_ids == 0)),
        },
    }


def pack(ids: np.ndarray, starts: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    rows = ids[starts[:, None] + np.arange(WINDOW_CHARS, dtype=np.int64)[None, :]]
    return (
        torch.as_tensor(rows[:, :-1], dtype=torch.long, device=device),
        torch.as_tensor(rows[:, 1:], dtype=torch.long, device=device),
    )


def load_model(device: torch.device) -> tuple[G50.GLIMLongContextLM, dict[str, Any]]:
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise DirectError("GLIM50 checkpoint hash mismatch")
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    old_ceiling = G50.DECAY_W_MAX
    try:
        G50.DECAY_W_MAX = float(payload["metadata"]["decay_ceiling_w"])
        model = G50.GLIMLongContextLM(payload["model_state"]["glim_emb.struct_table"])
    finally:
        G50.DECAY_W_MAX = old_ceiling
    incompatible = model.load_state_dict(payload["model_state"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise DirectError("GLIM50 state schema mismatch")
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    table = payload["model_state"]["glim_emb.struct_table"]
    if tuple(table.shape) != (2561, 58) or not set(torch.unique(table).tolist()).issubset({-1.0, 0.0, 1.0}):
        raise DirectError("GLIM58 frame-table contract failed")
    return model, payload


@torch.no_grad()
def capture_states(
    model: G50.GLIMLongContextLM,
    ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    started: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    states: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    base_target_probabilities: list[torch.Tensor] = []
    saturation = 0
    state_values = 0
    for offset in range(0, len(starts), BATCH_SIZE):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise TimeoutError("deadline while capturing RWKV states")
        x, y = pack(ids, starts[offset : offset + BATCH_SIZE], device)
        hidden = model.hidden(x)
        logits = model.head(hidden).float()
        probability = torch.softmax(logits, dim=-1)
        state_int = torch.round(hidden.float()).clamp(-32, 31).to(torch.int8)
        saturation += int(torch.count_nonzero((state_int == -32) | (state_int == 31)))
        state_values += int(state_int.numel())
        states.append(state_int.cpu())
        targets.append(y.to(torch.int16).cpu())
        base_target_probabilities.append(probability.gather(-1, y.unsqueeze(-1)).squeeze(-1).cpu())
    return (
        torch.cat(states),
        torch.cat(targets),
        torch.cat(base_target_probabilities),
        {"saturation_fraction": saturation / state_values, "state_values": state_values},
    )


def choose_holdouts(train_targets: torch.Tensor, val_targets: torch.Tensor, vocab_chars: str) -> list[int]:
    train_counts = torch.bincount(train_targets.long().reshape(-1), minlength=2561)
    val_counts = torch.bincount(val_targets.long().reshape(-1), minlength=2561)
    candidates: list[tuple[int, int, int]] = []
    for token_id, character in enumerate(vocab_chars, start=1):
        if "가" <= character <= "힣" and int(train_counts[token_id]) >= 10 and int(val_counts[token_id]) >= 3:
            candidates.append((int(train_counts[token_id]), -int(val_counts[token_id]), token_id))
    candidates.sort()
    if len(candidates) < HOLDOUT_COUNT:
        raise DirectError(f"only {len(candidates)} holdout candidates")
    return [token_id for _, _, token_id in candidates[:HOLDOUT_COUNT]]


def causal_attention(state_int: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    length = state_int.size(1)
    query = state_int.to(torch.float32)
    key = query * signs.view(1, 1, -1)
    scores = torch.matmul(query, key.transpose(1, 2)) / (64.0 * math.sqrt(state_int.size(-1)))
    allowed = torch.tril(torch.ones(length, length, dtype=torch.bool, device=state_int.device), diagonal=-1)
    weights = torch.softmax(scores.masked_fill(~allowed, -1e4), dim=-1)
    return weights * (torch.arange(length, device=state_int.device) > 0).view(1, length, 1)


def train_relation(
    states: torch.Tensor,
    targets: torch.Tensor,
    base_target_probability: torch.Tensor,
    holdouts: list[int],
    device: torch.device,
    started: float,
    epochs: int = EPOCHS,
) -> tuple[Q3Relation, dict[str, Any]]:
    torch.manual_seed(INIT_SEED)
    torch.cuda.manual_seed_all(INIT_SEED)
    relation = Q3Relation(states.size(-1)).to(device)
    optimizer = torch.optim.AdamW(relation.parameters(), lr=LR, weight_decay=0.0, foreach=False, fused=False)
    rng = np.random.default_rng(ORDER_SEED)
    holdout_tensor = torch.tensor(holdouts, dtype=torch.long, device=device)
    steps = 0
    gradient_nonzero_steps = 0
    nonfinite_gradients = 0
    history: list[float] = []
    eligible_targets = 0
    for _ in range(epochs):
        order = rng.permutation(len(states))
        epoch_loss = 0.0
        batches = 0
        for offset in range(0, len(order), BATCH_SIZE):
            if time.perf_counter() - started > DEADLINE_SECONDS:
                raise TimeoutError("deadline while training Q3 relation")
            indices = order[offset : offset + BATCH_SIZE]
            if len(indices) != BATCH_SIZE:
                continue
            state_int = states[indices].to(device=device, dtype=torch.int64)
            y = targets[indices].to(device=device, dtype=torch.long)
            base_p = base_target_probability[indices].to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            weights = causal_attention(state_int, relation.signs())
            target_mass = (weights * (y[:, :, None] == y[:, None, :])).sum(-1)
            probability = (1.0 - MIX) * base_p + MIX * target_mass
            position_mask = torch.arange(SEQ_LEN, device=device).view(1, -1) > 0
            holdout_mask = (y.unsqueeze(-1) == holdout_tensor.view(1, 1, -1)).any(-1)
            eligible = position_mask & ~holdout_mask
            loss = -torch.log(probability.clamp_min(torch.finfo(torch.float32).tiny)).masked_select(eligible).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite relation loss")
            loss.backward()
            gradient = relation.shadow.grad
            if gradient is None:
                raise DirectError("missing relation gradient")
            gradient_nonzero_steps += int(torch.count_nonzero(gradient) > 0)
            nonfinite_gradients += int(torch.count_nonzero(~torch.isfinite(gradient)))
            torch.nn.utils.clip_grad_norm_(relation.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if not torch.isfinite(relation.shadow).all():
                raise FloatingPointError("nonfinite relation parameter")
            epoch_loss += float(loss.detach())
            batches += 1
            steps += 1
            eligible_targets += int(eligible.sum())
        history.append(epoch_loss / max(batches, 1))
    signs = relation.signs().detach()
    return relation, {
        "steps": steps,
        "unique_training_characters": TRAIN_WINDOWS * WINDOW_CHARS,
        "processed_target_updates": eligible_targets,
        "gradient_nonzero_steps": gradient_nonzero_steps,
        "nonfinite_gradient_values": nonfinite_gradients,
        "negative_sign_fraction": float((signs < 0).float().mean()),
        "history": history,
    }


@torch.no_grad()
def evaluate(
    states: torch.Tensor,
    targets: torch.Tensor,
    model: G50.GLIMLongContextLM,
    signs: torch.Tensor,
    holdouts: list[int],
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    names = ("rwkv", "q3", "ownership_roll")
    window_loss = {name: [] for name in names}
    total_loss = {name: 0.0 for name in names}
    heldout_loss = {name: 0.0 for name in names}
    correct = {name: 0 for name in names}
    tokens = 0
    heldout_tokens = 0
    prediction_difference = 0
    mass_main = 0.0
    mass_control = 0.0
    eligible_mass = 0
    holdout_tensor = torch.tensor(holdouts, dtype=torch.long, device=device)
    for offset in range(0, len(states), BATCH_SIZE):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise TimeoutError("deadline while evaluating Q3 relation")
        state_int = states[offset : offset + BATCH_SIZE].to(device=device, dtype=torch.int64)
        y = targets[offset : offset + BATCH_SIZE].to(device=device, dtype=torch.long)
        hidden = state_int.to(torch.float32)  # only used for shape below; base is recomputed from raw window elsewhere
        del hidden
        # The frozen head consumes the original RWKV hidden state.  Rebuild it from
        # the exact registered input window so Q3 quantization never alters baseline logits.
        starts = CURRENT_EVAL_STARTS[offset : offset + len(y)]
        x, exact_y = pack(CURRENT_VAL_IDS, starts, device)
        if not torch.equal(y, exact_y):
            raise DirectError("cached target mismatch")
        base = torch.softmax(model(x).float(), dim=-1)
        weights = causal_attention(state_int, signs)
        values = {"q3": y, "ownership_roll": torch.roll(y, shifts=1, dims=0)}
        probabilities = {"rwkv": base}
        for name in ("q3", "ownership_roll"):
            cache = torch.zeros_like(base)
            cache.scatter_add_(2, values[name][:, None, :].expand(len(y), SEQ_LEN, SEQ_LEN), weights)
            probability = (1.0 - MIX) * base + MIX * cache
            probability[:, 0] = base[:, 0]
            probabilities[name] = probability
        heldout_mask = (y.unsqueeze(-1) == holdout_tensor.view(1, 1, -1)).any(-1)
        heldout_tokens += int(heldout_mask.sum())
        for name in names:
            target_probability = probabilities[name].gather(-1, y.unsqueeze(-1)).squeeze(-1)
            bits = -torch.log2(target_probability.clamp_min(torch.finfo(torch.float32).tiny))
            total_loss[name] += float(bits.sum())
            heldout_loss[name] += float(bits.masked_select(heldout_mask).sum())
            window_loss[name].extend(bits.mean(-1).cpu().tolist())
            correct[name] += int(torch.count_nonzero(probabilities[name].argmax(-1) == y))
        prediction_difference += int(torch.count_nonzero(probabilities["q3"].argmax(-1) != probabilities["rwkv"].argmax(-1)))
        valid = (torch.arange(SEQ_LEN, device=device) > 0).view(1, -1).expand(len(y), -1)
        main_target_mass = (weights * (y[:, :, None] == values["q3"][:, None, :])).sum(-1)
        control_target_mass = (weights * (y[:, :, None] == values["ownership_roll"][:, None, :])).sum(-1)
        mass_main += float(main_target_mass.masked_select(valid).sum())
        mass_control += float(control_target_mass.masked_select(valid).sum())
        eligible_mass += int(valid.sum())
        tokens += int(y.numel())
    arms = {
        name: {
            "bpc": total_loss[name] / tokens,
            "accuracy": correct[name] / tokens,
            "heldout_bpc": heldout_loss[name] / max(heldout_tokens, 1),
        }
        for name in names
    }
    delta = np.asarray(window_loss["q3"]) - np.asarray(window_loss["rwkv"])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, len(delta), size=(BOOTSTRAP_REPS, len(delta)))
    bootstrap = delta[indices].mean(1)
    return {
        "tokens": tokens,
        "heldout_tokens": heldout_tokens,
        "arms": arms,
        "q3_minus_rwkv_window_bpc": delta.tolist(),
        "bootstrap_95": [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))],
        "prediction_difference_fraction": prediction_difference / tokens,
        "target_attention_mass_gap": (mass_main - mass_control) / eligible_mass,
    }


# These are set only inside the sealed run path.  Keeping them out of evaluate's
# public arguments makes accidental use of a different evaluation split fail.
CURRENT_VAL_IDS: np.ndarray
CURRENT_EVAL_STARTS: np.ndarray


@torch.no_grad()
def next_probabilities(
    sequence: list[int],
    model: G50.GLIMLongContextLM,
    signs: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    context = sequence[-SEQ_LEN:]
    x = torch.tensor(context, dtype=torch.long, device=device).view(1, -1)
    hidden = model.hidden(x)
    base = torch.softmax(model.head(hidden[:, -1:]).float()[0, 0], dim=-1)
    if len(context) <= 1:
        return base, base, {"dot_mismatches": 0, "sum_error": float((base.sum() - 1).abs())}
    state_int = torch.round(hidden.float()).clamp(-32, 31).to(torch.int64)[0]
    query = state_int[-1]
    keys = (state_int[:-1].to(torch.float32) * signs.view(1, -1)).to(torch.int64)
    query_numpy = query.cpu().numpy().astype(np.int64, copy=False)
    key_numpy = keys.cpu().numpy().astype(np.int64, copy=False)
    direct = key_numpy @ query_numpy
    packed = G490.packed_query_key_dot(query_numpy, key_numpy)
    scores = torch.from_numpy(packed).to(device=device, dtype=torch.float32) / (64.0 * math.sqrt(512.0))
    weights = torch.softmax(scores, dim=-1)
    values = torch.tensor(context[1:], dtype=torch.long, device=device)
    cache = torch.zeros_like(base)
    cache.scatter_add_(0, values, weights)
    q3_probability = (1.0 - MIX) * base + MIX * cache
    return base, q3_probability, {
        "dot_mismatches": int(np.count_nonzero(direct != packed)),
        "sum_error": float((q3_probability.sum() - 1).abs()),
    }


@torch.no_grad()
def generate(
    prompt_ids: list[int],
    model: G50.GLIMLongContextLM,
    signs: torch.Tensor,
    device: torch.device,
    steps: int,
    started: float,
) -> tuple[list[int], list[int], dict[str, Any]]:
    base_sequence = list(prompt_ids)
    q3_sequence = list(prompt_ids)
    base_generated: list[int] = []
    q3_generated: list[int] = []
    mismatches = 0
    max_sum_error = 0.0
    for _ in range(steps):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise TimeoutError("deadline while generating")
        base_probability, _, _ = next_probabilities(base_sequence, model, signs, device)
        _, q3_probability, audit = next_probabilities(q3_sequence, model, signs, device)
        base_token = int(base_probability.argmax())
        q3_token = int(q3_probability.argmax())
        base_sequence.append(base_token)
        q3_sequence.append(q3_token)
        base_generated.append(base_token)
        q3_generated.append(q3_token)
        mismatches += audit["dot_mismatches"]
        max_sum_error = max(max_sum_error, audit["sum_error"])
    return base_generated, q3_generated, {"packed_dot_mismatches": mismatches, "probability_sum_max_error": max_sum_error}


def period_ratio(ids: list[int]) -> float:
    values = np.asarray(ids)
    return max(float(np.mean(values[period:] == values[:-period])) for period in range(1, 9))


def repeat4(ids: list[int]) -> float:
    rows = [tuple(ids[index : index + 4]) for index in range(len(ids) - 3)]
    return 1.0 - len(set(rows)) / max(len(rows), 1)


def output_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    for record in records:
        text = record["text"]
        words = re.findall(r"[가-힣]+", text)
        record["metrics"] = {
            "nonspace": sum(not character.isspace() for character in text) / len(text),
            "unique_hangul": len({character for character in text if "가" <= character <= "힣"}),
            "unique_words": len(set(words)),
            "period_1_8": period_ratio(record["ids"]),
            "repeat4": repeat4(record["ids"]),
        }
    summary = {
        "min_nonspace": min(row["metrics"]["nonspace"] for row in records),
        "min_unique_hangul": min(row["metrics"]["unique_hangul"] for row in records),
        "min_unique_words": min(row["metrics"]["unique_words"] for row in records),
        "max_period_1_8": max(row["metrics"]["period_1_8"] for row in records),
        "max_repeat4": max(row["metrics"]["repeat4"] for row in records),
    }
    gates = {
        "nonspace": summary["min_nonspace"] >= 0.70,
        "unique_hangul": summary["min_unique_hangul"] >= 12,
        "unique_words": summary["min_unique_words"] >= 8,
        "period": summary["max_period_1_8"] <= 0.50,
        "repeat4": summary["max_repeat4"] <= 0.50,
    }
    return {"records": records, "summary": summary, "gates": gates, "gate_count": sum(gates.values())}


def self_test() -> dict[str, Any]:
    torch.manual_seed(1)
    state = torch.randint(-32, 32, (2, 7, 16), dtype=torch.int64)
    relation = Q3Relation(16)
    weights = causal_attention(state, relation.signs())
    signs = relation.signs().detach().to(torch.int64)
    query = state[0].numpy()
    key = (state[0] * signs).numpy()
    packed = G489.packed_xnor_audit(query, key)
    checks = {
        "causal_future_zero": int(torch.count_nonzero(torch.triu(weights, diagonal=0))) == 0,
        "rows_normalized_after_first": float((weights[:, 1:].sum(-1) - 1).abs().max()) <= 1e-6,
        "packed_xnor_exact": packed["q3_dot_xnor_mismatches"] == 0,
        "two_cycle_detected": period_ratio([1, 2] * 24) == 1.0,
    }
    return {"verdict": "GLIM100_SELF_TEST_PASS" if all(checks.values()) else "SELF_TEST_FAIL", "checks": checks}


def execute(mode: str) -> dict[str, Any]:
    configure_float32()
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise DirectError("CUDA required")
    device = torch.device("cuda")
    model, payload = load_model(device)
    data = load_data(payload["vocab_chars"])
    train_count = TRAIN_WINDOWS if mode == "run" else BATCH_SIZE
    val_count = VAL_WINDOWS if mode == "run" else BATCH_SIZE
    train_states, train_targets, train_base_p, train_quant = capture_states(
        model, data["train_ids"], data["train_starts"][:train_count], device, started
    )
    val_states, val_targets, _, val_quant = capture_states(
        model, data["val_ids"], data["val_starts"][:val_count], device, started
    )
    holdouts = choose_holdouts(train_targets, val_targets, payload["vocab_chars"])
    relation, training = train_relation(
        train_states, train_targets, train_base_p, holdouts, device, started, EPOCHS if mode == "run" else 1
    )
    signs = relation.signs().detach()
    first = val_states[:1].to(torch.int64)
    packed = G489.packed_xnor_audit(first[0].numpy(), (first[0] * signs.cpu().to(torch.int64)).numpy())

    global CURRENT_VAL_IDS, CURRENT_EVAL_STARTS
    CURRENT_VAL_IDS = data["val_ids"]
    CURRENT_EVAL_STARTS = data["val_starts"][:val_count]
    quality = evaluate(val_states, val_targets, model, signs, holdouts, device, started)

    prompt_count = len(PROMPTS) if mode == "run" else 1
    generation_steps = GENERATION_STEPS if mode == "run" else 4
    base_records: list[dict[str, Any]] = []
    q3_records: list[dict[str, Any]] = []
    generation_audit = {"packed_dot_mismatches": 0, "probability_sum_max_error": 0.0}
    for prompt in PROMPTS[:prompt_count]:
        ids = [data["char_to_id"].get(character, 0) for character in prompt]
        if 0 in ids:
            raise DirectError("prompt OOV")
        base_ids, q3_ids, audit = generate(ids, model, signs, device, generation_steps, started)
        base_records.append({"prompt": prompt, "ids": base_ids, "text": "".join(data["id_to_char"].get(value, "�") for value in base_ids)})
        q3_records.append({"prompt": prompt, "ids": q3_ids, "text": "".join(data["id_to_char"].get(value, "�") for value in q3_ids)})
        generation_audit["packed_dot_mismatches"] += audit["packed_dot_mismatches"]
        generation_audit["probability_sum_max_error"] = max(generation_audit["probability_sum_max_error"], audit["probability_sum_max_error"])

    if mode == "preflight":
        checks = {
            "checkpoint_exact": True,
            "actual_data_and_list_types": True,
            "q3_saturation_le_2pct": max(train_quant["saturation_fraction"], val_quant["saturation_fraction"]) <= 0.02,
            "holdouts_exist": len(holdouts) == HOLDOUT_COUNT,
            "gradient_path_alive": training["gradient_nonzero_steps"] == training["steps"] and training["nonfinite_gradient_values"] == 0,
            "packed_xnor_exact": packed["q3_dot_xnor_mismatches"] == 0,
            "actual_scorer_finite": all(math.isfinite(row["bpc"]) for row in quality["arms"].values()),
            "actual_generation_complete": len(base_records[0]["ids"]) == generation_steps and len(q3_records[0]["ids"]) == generation_steps,
            "official_score_unopened": train_count == val_count == BATCH_SIZE,
        }
        result = {
            "verdict": "GLIM100_PREFLIGHT_PASS" if all(checks.values()) else "GLIM100_PREFLIGHT_BLOCKED",
            "mode": mode,
            "checks": checks,
            "score_opened": False,
            "performance": "REDACTED_UNOPENED",
            "elapsed_seconds": time.perf_counter() - started,
            "device": torch.cuda.get_device_name(0),
            "asset_hashes": {"checkpoint": sha256_file(CHECKPOINT), "code": sha256_file(Path(__file__)), "card": sha256_file(CARD)},
        }
        atomic_json(PREFLIGHT, result)
        return result

    if not PREFLIGHT.is_file():
        raise DirectError("preflight receipt missing")
    receipt = json.loads(PREFLIGHT.read_text(encoding="utf-8"))
    if receipt.get("verdict") != "GLIM100_PREFLIGHT_PASS":
        raise DirectError("preflight did not pass")
    if receipt["asset_hashes"]["code"] != sha256_file(Path(__file__)) or receipt["asset_hashes"]["card"] != sha256_file(CARD):
        raise DirectError("code/card changed after preflight")

    base_output = output_summary(base_records)
    q3_output = output_summary(q3_records)
    arms = quality["arms"]
    direct_gates = {
        "q3_saturation_le_2pct": max(train_quant["saturation_fraction"], val_quant["saturation_fraction"]) <= 0.02,
        "negative_sign_fraction_10_90pct": 0.10 <= training["negative_sign_fraction"] <= 0.90,
        "all_gradient_steps_nonzero_finite": training["gradient_nonzero_steps"] == training["steps"] and training["nonfinite_gradient_values"] == 0,
        "packed_xnor_exact": packed["q3_dot_xnor_mismatches"] == 0 and generation_audit["packed_dot_mismatches"] == 0,
        "prediction_difference_ge_5pct": quality["prediction_difference_fraction"] >= 0.05,
        "target_mass_gap_ge_002": quality["target_attention_mass_gap"] >= 0.02,
    }
    performance_gates = {
        "overall_gain_ge_001": arms["rwkv"]["bpc"] - arms["q3"]["bpc"] >= 0.01,
        "ownership_gain_ge_002": arms["ownership_roll"]["bpc"] - arms["q3"]["bpc"] >= 0.02,
        "heldout_gain_ge_0005_and_32": quality["heldout_tokens"] >= 32 and arms["rwkv"]["heldout_bpc"] - arms["q3"]["heldout_bpc"] >= 0.005,
        "bootstrap_upper_lt_zero": quality["bootstrap_95"][1] < 0,
        "output_nonregression": q3_output["gate_count"] >= base_output["gate_count"] and q3_output["summary"]["max_period_1_8"] <= base_output["summary"]["max_period_1_8"] + 0.02 and q3_output["summary"]["max_repeat4"] <= base_output["summary"]["max_repeat4"] + 0.02,
    }
    passed = all(direct_gates.values()) and all(performance_gates.values())
    result = {
        "verdict": "GLIM100_LOCAL_PASS_AUTHORIZE_COLAB" if passed else "GLIM100_LOCAL_FAIL_NO_COLAB",
        "mode": mode,
        "code_version": CODE_VERSION,
        "device": torch.cuda.get_device_name(0),
        "elapsed_seconds": time.perf_counter() - started,
        "data": data["audit"],
        "holdout_ids": holdouts,
        "holdout_characters": [data["id_to_char"][value] for value in holdouts],
        "quantization": {"train": train_quant, "validation": val_quant},
        "training": training,
        "packed_xnor": packed,
        "quality": quality,
        "outputs": {"rwkv": base_output, "rwkv_q3": q3_output},
        "generation_audit": generation_audit,
        "direct_gates": direct_gates,
        "performance_gates": performance_gates,
        "colab_authorized": passed,
        "claim_boundary": "frozen GLIM1 RWKV plus 512 learned Q3 signs; local adapter direct gate, not full-scale structural proof",
        "asset_hashes": {"checkpoint": sha256_file(CHECKPOINT), "code": sha256_file(Path(__file__)), "card": sha256_file(CARD), "preflight": sha256_file(PREFLIGHT)},
        "cost": {
            "wall_seconds": time.perf_counter() - started,
            "unique_train_characters": TRAIN_WINDOWS * WINDOW_CHARS,
            "unique_validation_region_characters": VAL_SOURCE_END - VAL_SOURCE_START,
            "evaluated_target_characters": quality["tokens"],
            "generated_characters_per_arm": len(PROMPTS) * GENERATION_STEPS,
            "optimizer_steps": training["steps"],
            "external_pretrained_models": 0,
            "agents": 1,
            "stop_class": "completed" if passed else "valid_negative",
        },
    }
    atomic_json(RESULTS, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("self-test", "preflight", "run"), default="self-test")
    args = parser.parse_args()
    if args.mode == "self-test":
        result = self_test()
    else:
        result = execute(args.mode)
    print(result["verdict"])


if __name__ == "__main__":
    main()
