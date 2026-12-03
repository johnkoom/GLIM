#!/usr/bin/env python3
"""GLIM58A: event-change-conditioned write gate inside the last RWKV layer.

The frozen GLIM50 body is preserved.  Only one zero-start value per hidden
channel is learned.  The current write weight is scaled by the change between
the current and previous normalized contextual states.  Zero gate is exactly
GLIM50; a deranged-time control preserves the change distribution.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_57A_LAST_MLP_LINK_GATE_LOCAL as previous
from GLIM_50_GENERATE_LOCAL import (
    block_step,
    choose_token,
    load_checkpoint,
    seed_everything,
    verify_full_step,
)


glim50 = previous.glim50
p = previous.p
q = previous.q
EXPERIMENT_NAME = "GLIM58A_EVENT_CHANGE_RWKV_WRITE_GATE"
EXPECTED_CHECKPOINT_SHA256 = previous.EXPECTED_CHECKPOINT_SHA256
SEEDS = (591, 592, 593)
SEQ_LEN = previous.SEQ_LEN
TRAIN_WINDOWS = previous.TRAIN_WINDOWS
VAL_WINDOWS = previous.VAL_WINDOWS
TRAIN_STEPS = previous.TRAIN_STEPS
BATCH_SIZE = previous.BATCH_SIZE
LEARNING_RATE = 1.0e-2
ROLE_STEPS = previous.ROLE_STEPS
ROLE_LR = previous.ROLE_LR
GENERATION_PROMPTS = previous.GENERATION_PROMPTS
GENERATION_LENGTH = previous.GENERATION_LENGTH


@dataclass(frozen=True)
class ChangeStats:
    mean: float
    std: float


class EventWriteGate(nn.Module):
    """One zero-start write value for every existing RWKV channel."""

    def __init__(self) -> None:
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(glim50.HIDDEN))

    def forward(self, change_z: torch.Tensor) -> torch.Tensor:
        return 1.0 + torch.tanh(
            change_z.unsqueeze(-1) * self.beta.view(1, 1, -1)
        )


def raw_change(normalized: torch.Tensor) -> torch.Tensor:
    previous_state = torch.zeros_like(normalized)
    previous_state[:, 1:] = normalized[:, :-1]
    value = (normalized - previous_state).abs().mean(dim=-1)
    value[:, 0] = 0.0
    return value


def standardized_change(
    normalized: torch.Tensor,
    stats: ChangeStats,
    mode: str,
) -> torch.Tensor:
    value = raw_change(normalized)
    z = (value - stats.mean) / max(stats.std, 1.0e-6)
    z[:, 0] = 0.0
    z = z.clamp(-4.0, 4.0)
    if mode == "aligned":
        return z
    if mode == "history_deranged":
        return torch.roll(z, shifts=(1, 17), dims=(0, 1))
    raise ValueError(mode)


def time_mix_with_write_gate(
    tm: nn.Module,
    x: torch.Tensor,
    gate: EventWriteGate,
    change_z: torch.Tensor,
) -> torch.Tensor:
    batch, length, dim = x.shape
    previous_state = torch.zeros_like(x)
    previous_state[:, 1:] = x[:, :-1]
    mix_r = torch.sigmoid(tm.mu_r)
    mix_k = torch.sigmoid(tm.mu_k)
    mix_v = torch.sigmoid(tm.mu_v)
    receptance = torch.sigmoid(
        tm.W_r(mix_r * x + (1.0 - mix_r) * previous_state)
    )
    key = tm.W_k(mix_k * x + (1.0 - mix_k) * previous_state)
    value = tm.W_v(mix_v * x + (1.0 - mix_v) * previous_state)

    work_dtype = (
        torch.float32
        if x.dtype in (torch.float16, torch.bfloat16)
        else x.dtype
    )
    decay = torch.exp(
        torch.clamp(tm.w, max=tm.decay_w_max)
    ).to(dtype=work_dtype)
    weight = torch.exp(
        torch.clamp(
            tm.w.to(dtype=work_dtype).view(1, 1, dim)
            + key.to(dtype=work_dtype),
            max=30.0,
        )
    )
    write_factor = gate(change_z).to(dtype=work_dtype)
    effective_weight = weight * write_factor
    weighted_value = effective_weight * value.to(dtype=work_dtype)
    numerator = torch.zeros(
        batch, dim, device=x.device, dtype=work_dtype
    )
    denominator = torch.zeros(
        batch, dim, device=x.device, dtype=work_dtype
    )
    output = torch.empty(
        batch, length, dim, device=x.device, dtype=work_dtype
    )
    for start in range(0, length, tm.chunk_size):
        end = min(start + tm.chunk_size, length)
        value_chunk = weighted_value[:, start:end]
        weight_chunk = effective_weight[:, start:end]
        numerator_before, numerator = tm._parallel_decay_scan(
            numerator, value_chunk, decay
        )
        denominator_before, denominator = tm._parallel_decay_scan(
            denominator, weight_chunk, decay
        )
        output[:, start:end] = (
            numerator_before + value_chunk
        ) / (denominator_before + weight_chunk + 1.0e-8)
    return tm.W_o((receptance.to(work_dtype) * output).to(x.dtype))


def last_block_hidden(
    model: nn.Module,
    before_last: torch.Tensor,
    gate: EventWriteGate,
    stats: ChangeStats,
    mode: str,
) -> torch.Tensor:
    last = model.blocks[-1]
    normalized = last.ln1(before_last)
    change_z = standardized_change(normalized, stats, mode)
    time_output = time_mix_with_write_gate(
        last.tm, normalized, gate, change_z
    )
    hidden = before_last + last.drop(time_output)
    hidden = hidden + last.drop(last.cm(last.ln2(hidden)))
    return hidden


@dataclass
class CachePack:
    before_last: torch.Tensor
    targets: torch.Tensor

    def __len__(self) -> int:
        return int(self.before_last.shape[0])


@torch.inference_mode()
def cache_windows(
    model: nn.Module,
    windows: torch.Tensor,
    device: torch.device,
) -> CachePack:
    hidden_rows = []
    target_rows = []
    for begin in range(0, len(windows), BATCH_SIZE):
        rows = windows[begin : begin + BATCH_SIZE].to(device)
        x = model.glim_emb(rows[:, :-1])
        for block in model.blocks[:-1]:
            x = block(x)
        hidden_rows.append(x.half().cpu())
        target_rows.append(rows[:, 1:].cpu())
    return CachePack(
        before_last=torch.cat(hidden_rows),
        targets=torch.cat(target_rows),
    )


@torch.inference_mode()
def compute_change_stats(
    model: nn.Module,
    pack: CachePack,
    device: torch.device,
) -> ChangeStats:
    rows = []
    last = model.blocks[-1]
    for begin in range(0, len(pack), BATCH_SIZE):
        x = pack.before_last[begin : begin + BATCH_SIZE].to(
            device=device, dtype=torch.float32
        )
        change = raw_change(last.ln1(x))[:, 1:]
        rows.append(change.flatten().cpu())
    values = torch.cat(rows)
    return ChangeStats(
        mean=float(values.mean()),
        std=float(values.std(unbiased=False).clamp_min(1.0e-6)),
    )


@torch.inference_mode()
def evaluate_cached(
    model: nn.Module,
    gate: EventWriteGate,
    stats: ChangeStats,
    pack: CachePack,
    mode: str,
    device: torch.device,
) -> dict[str, float]:
    losses = []
    for begin in range(0, len(pack), BATCH_SIZE):
        end = min(begin + BATCH_SIZE, len(pack))
        x = pack.before_last[begin:end].to(
            device=device, dtype=torch.float32
        )
        hidden = last_block_hidden(model, x, gate, stats, mode)
        logits = model.head(hidden)
        target = pack.targets[begin:end].to(device)
        losses.append(
            F.cross_entropy(
                logits.float().transpose(1, 2),
                target,
                reduction="none",
            ).cpu()
        )
    values = torch.cat(losses)
    ce = float(values.mean())
    return {
        "ce": ce,
        "bpc": ce / math.log(2.0),
        "ppl": math.exp(min(ce, 20.0)),
    }


def train_gate(
    model: nn.Module,
    pack: CachePack,
    stats: ChangeStats,
    seed: int,
    mode: str,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    seed_everything(seed)
    gate = EventWriteGate().to(device)
    optimizer = torch.optim.AdamW(
        gate.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )
    generator = np.random.default_rng(seed + 21001)
    schedule = generator.integers(
        0, len(pack), size=(TRAIN_STEPS, BATCH_SIZE), dtype=np.int32
    )
    history = []
    for step, raw_indices in enumerate(schedule, start=1):
        indices = torch.from_numpy(raw_indices).long()
        x = pack.before_last[indices].to(
            device=device, dtype=torch.float32
        )
        target = pack.targets[indices].to(device)
        optimizer.zero_grad(set_to_none=True)
        hidden = last_block_hidden(model, x, gate, stats, mode)
        logits = model.head(hidden)
        loss = F.cross_entropy(logits.float().transpose(1, 2), target)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite event-write gradient")
        optimizer.step()
        if step in {1, 30, 60, 120, TRAIN_STEPS}:
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "gradient": float(gradient.detach().cpu()),
                    "beta_abs_mean": float(
                        gate.beta.abs().mean().detach().cpu()
                    ),
                    "beta_abs_max": float(
                        gate.beta.abs().max().detach().cpu()
                    ),
                }
            )
    state = {
        name: value.detach().cpu().clone()
        for name, value in gate.state_dict().items()
    }
    return state, {
        "mode": mode,
        "steps": TRAIN_STEPS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "history": history,
    }


def load_gate(
    state: dict[str, torch.Tensor],
    device: torch.device,
) -> EventWriteGate:
    gate = EventWriteGate().to(device)
    gate.load_state_dict(state, strict=True)
    gate.eval()
    return gate


@dataclass
class QueryPack:
    sequences: list[torch.Tensor]
    labels: torch.Tensor


@torch.inference_mode()
def cache_queries(
    model: nn.Module,
    rows: Sequence[q.QueryRow],
    char_to_id: dict[str, int],
    device: torch.device,
) -> QueryPack:
    sequences = []
    labels = []
    for row in rows:
        ids = torch.tensor(
            [[char_to_id.get(character, 0) for character in row.query]],
            device=device,
            dtype=torch.long,
        )
        x = model.glim_emb(ids)
        for block in model.blocks[:-1]:
            x = block(x)
        sequences.append(x[0].half().cpu())
        labels.append(row.role)
    return QueryPack(
        sequences=sequences,
        labels=torch.tensor(labels, dtype=torch.float32),
    )


def query_hidden(
    model: nn.Module,
    gate: EventWriteGate,
    stats: ChangeStats,
    pack: QueryPack,
    mode: str,
    device: torch.device,
) -> torch.Tensor:
    rows = []
    with torch.no_grad():
        for sequence in pack.sequences:
            x = sequence.unsqueeze(0).to(
                device=device, dtype=torch.float32
            )
            hidden = last_block_hidden(model, x, gate, stats, mode)
            rows.append(hidden[0, -1].detach())
    return torch.stack(rows).clone()


def role_probe(
    model: nn.Module,
    gate: EventWriteGate,
    stats: ChangeStats,
    mode: str,
    train: QueryPack,
    sealed: QueryPack,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    train_x = query_hidden(model, gate, stats, train, mode, device)
    sealed_x = query_hidden(model, gate, stats, sealed, mode, device)
    train_y = train.labels.to(device)
    sealed_y = sealed.labels
    seed_everything(seed + 21101)
    head = nn.Linear(train_x.shape[-1], 1).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=ROLE_LR, weight_decay=1.0e-4
    )
    for _ in range(ROLE_STEPS):
        optimizer.zero_grad(set_to_none=True)
        logits = head(train_x).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, train_y)
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        train_predictions = (head(train_x).squeeze(-1) >= 0).float().cpu()
        sealed_predictions = (
            head(sealed_x).squeeze(-1) >= 0
        ).float().cpu()
    return {
        "train_accuracy": float(
            (train_predictions == train.labels).float().mean()
        ),
        "sealed_accuracy": float(
            (sealed_predictions == sealed_y).float().mean()
        ),
        "sealed_agent_accuracy": float(
            (
                sealed_predictions[sealed_y == 1]
                == sealed_y[sealed_y == 1]
            )
            .float()
            .mean()
        ),
        "sealed_patient_accuracy": float(
            (
                sealed_predictions[sealed_y == 0]
                == sealed_y[sealed_y == 0]
            )
            .float()
            .mean()
        ),
    }


def event_time_mix_step(
    tm: nn.Module,
    x_t: torch.Tensor,
    state,
    gate: EventWriteGate,
    stats: ChangeStats,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    work_dtype = (
        torch.float32
        if x_t.dtype in (torch.float16, torch.bfloat16)
        else x_t.dtype
    )
    x_work = x_t.to(work_dtype)
    if state is None:
        previous_state = torch.zeros_like(x_work)
        numerator = torch.zeros_like(x_work)
        denominator = torch.zeros_like(x_work)
        z = torch.zeros(x_work.shape[0], 1, device=x_work.device)
    else:
        previous_state, numerator, denominator = state
        change = (x_work - previous_state).abs().mean(dim=-1, keepdim=True)
        z = ((change - stats.mean) / max(stats.std, 1.0e-6)).clamp(
            -4.0, 4.0
        )
    mix_r = torch.sigmoid(tm.mu_r).to(work_dtype)
    mix_k = torch.sigmoid(tm.mu_k).to(work_dtype)
    mix_v = torch.sigmoid(tm.mu_v).to(work_dtype)
    receptance = torch.sigmoid(
        tm.W_r(
            (
                mix_r * x_work
                + (1.0 - mix_r) * previous_state
            ).to(x_t.dtype)
        )
    ).to(work_dtype)
    key = tm.W_k(
        (
            mix_k * x_work + (1.0 - mix_k) * previous_state
        ).to(x_t.dtype)
    ).to(work_dtype)
    value = tm.W_v(
        (
            mix_v * x_work + (1.0 - mix_v) * previous_state
        ).to(x_t.dtype)
    ).to(work_dtype)
    weight = torch.exp(
        torch.clamp(tm.w.to(work_dtype).view(1, -1) + key, max=30.0)
    )
    factor = gate(z.view(z.shape[0], 1)).squeeze(1).to(work_dtype)
    effective_weight = weight * factor
    output = (
        numerator + effective_weight * value
    ) / (denominator + effective_weight + 1.0e-8)
    decay = torch.exp(
        torch.clamp(tm.w.to(work_dtype), max=tm.decay_w_max)
    ).view(1, -1)
    next_numerator = (
        decay * numerator + effective_weight * value
    )
    next_denominator = decay * denominator + effective_weight
    projected = tm.W_o((receptance * output).to(x_t.dtype))
    return projected, (x_work, next_numerator, next_denominator)


@torch.inference_mode()
def step_with_gate(
    model: nn.Module,
    gate: EventWriteGate,
    stats: ChangeStats,
    token_ids: torch.Tensor,
    states,
) -> tuple[torch.Tensor, list[Any]]:
    x_t = model.glim_emb(token_ids).squeeze(1)
    if states is None:
        states = [None] * len(model.blocks)
    next_states = []
    for block, state in zip(model.blocks[:-1], states[:-1]):
        x_t, next_state = block_step(block, x_t, state)
        next_states.append(next_state)
    last = model.blocks[-1]
    time_output, next_state = event_time_mix_step(
        last.tm, last.ln1(x_t), states[-1], gate, stats
    )
    x_t = x_t + last.drop(time_output)
    x_t = x_t + last.drop(last.cm(last.ln2(x_t)))
    next_states.append(next_state)
    return model.head(x_t), next_states


@torch.inference_mode()
def generate_with_gate(
    model: nn.Module,
    gate: EventWriteGate,
    stats: ChangeStats,
    prompt: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
    max_new: int,
    temperature: float,
    top_k: int,
    seed: int,
) -> str:
    seed_everything(seed)
    states = None
    logits = None
    prompt_ids = [char_to_id.get(character, 0) for character in prompt]
    if not prompt_ids:
        prompt_ids = [char_to_id.get(" ", 0)]
    for token_id in prompt_ids:
        token = torch.tensor([[token_id]], device=device)
        logits, states = step_with_gate(
            model, gate, stats, token, states
        )
    generated = []
    for _ in range(max_new):
        selected = choose_token(logits[0], temperature, top_k)
        generated.append(id_to_char.get(selected, "<UNK>"))
        token = torch.tensor([[selected]], device=device)
        logits, states = step_with_gate(
            model, gate, stats, token, states
        )
    return "".join(generated)


def generation_audit(
    model: nn.Module,
    gate: EventWriteGate,
    stats: ChangeStats,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
) -> dict[str, Any]:
    started = time.perf_counter()
    records = []
    for generation_mode, temperature, top_k, seed_base in (
        ("greedy", 0.0, 0, 21000),
        ("sample", 0.8, 40, 21500),
    ):
        for index, prompt in enumerate(GENERATION_PROMPTS):
            continuation = generate_with_gate(
                model,
                gate,
                stats,
                prompt,
                char_to_id,
                id_to_char,
                device,
                GENERATION_LENGTH,
                temperature,
                top_k,
                seed_base + index,
            )
            records.append(
                {
                    "mode": generation_mode,
                    "prompt": prompt,
                    "seed": seed_base + index,
                    "temperature": temperature,
                    "top_k": top_k,
                    "continuation": continuation,
                    **p.text_metrics(continuation),
                }
            )
    return {
        "records": records,
        "mean_trigram_repeat_rate": float(
            np.mean([row["trigram_repeat_rate"] for row in records])
        ),
        "mean_unique_character_ratio": float(
            np.mean([row["unique_character_ratio"] for row in records])
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    checkpoint = Path(args.checkpoint).resolve()
    corpus = Path(args.corpus).resolve()
    output = Path(args.output).resolve()
    sidecar = Path(args.sidecar).resolve()
    device = torch.device(args.device)
    model, metadata, char_to_id, id_to_char = load_checkpoint(
        checkpoint, device
    )
    if metadata["checkpoint_sha256"] != EXPECTED_CHECKPOINT_SHA256:
        raise AssertionError("checkpoint SHA mismatch")
    model.requires_grad_(False).float().eval()
    verification = verify_full_step(model, len(id_to_char), device)
    train_ids, val_ids, corpus_audit = p.load_local_corpus(
        corpus, char_to_id, 5901
    )
    train_windows = p.fixed_windows(train_ids, TRAIN_WINDOWS, 5902)
    val_windows = p.fixed_windows(val_ids, VAL_WINDOWS, 5903)
    train_cache = cache_windows(model, train_windows, device)
    val_cache = cache_windows(model, val_windows, device)
    stats = compute_change_stats(model, train_cache, device)
    train_queries = cache_queries(
        model,
        q.build_query_rows("train", q.a.d.TRAIN_FAMILIES),
        char_to_id,
        device,
    )
    sealed_queries = cache_queries(
        model,
        q.build_query_rows("sealed", q.a.d.SEALED_FAMILIES),
        char_to_id,
        device,
    )
    zero_state = EventWriteGate().state_dict()
    zero_gate = load_gate(zero_state, device)
    zero_bpc = evaluate_cached(
        model, zero_gate, stats, val_cache, "aligned", device
    )
    seed_rows = []
    primary_state = None
    for seed in SEEDS:
        aligned_state, aligned_training = train_gate(
            model, train_cache, stats, seed, "aligned", device
        )
        deranged_state, deranged_training = train_gate(
            model,
            train_cache,
            stats,
            seed,
            "history_deranged",
            device,
        )
        aligned_gate = load_gate(aligned_state, device)
        deranged_gate = load_gate(deranged_state, device)
        aligned_bpc = evaluate_cached(
            model, aligned_gate, stats, val_cache, "aligned", device
        )
        deranged_bpc = evaluate_cached(
            model,
            deranged_gate,
            stats,
            val_cache,
            "history_deranged",
            device,
        )
        zero_role = role_probe(
            model,
            zero_gate,
            stats,
            "aligned",
            train_queries,
            sealed_queries,
            seed,
            device,
        )
        aligned_role = role_probe(
            model,
            aligned_gate,
            stats,
            "aligned",
            train_queries,
            sealed_queries,
            seed,
            device,
        )
        deranged_role = role_probe(
            model,
            deranged_gate,
            stats,
            "history_deranged",
            train_queries,
            sealed_queries,
            seed,
            device,
        )
        aligned_gain = zero_bpc["bpc"] - aligned_bpc["bpc"]
        deranged_gain = zero_bpc["bpc"] - deranged_bpc["bpc"]
        seed_rows.append(
            {
                "seed": seed,
                "zero": {"validation": zero_bpc, "role": zero_role},
                "aligned": {
                    "validation": aligned_bpc,
                    "role": aligned_role,
                    "training": aligned_training,
                },
                "history_deranged": {
                    "validation": deranged_bpc,
                    "role": deranged_role,
                    "training": deranged_training,
                },
                "aligned_bpc_gain": aligned_gain,
                "deranged_bpc_gain": deranged_gain,
                "aligned_minus_deranged_gain": aligned_gain - deranged_gain,
                "aligned_role_gain": (
                    aligned_role["sealed_accuracy"]
                    - zero_role["sealed_accuracy"]
                ),
            }
        )
        if seed == SEEDS[0]:
            primary_state = aligned_state
    if primary_state is None:
        raise AssertionError("primary state missing")
    primary_gate = load_gate(primary_state, device)
    baseline_generation = generation_audit(
        model,
        zero_gate,
        stats,
        char_to_id,
        id_to_char,
        device,
    )
    candidate_generation = generation_audit(
        model,
        primary_gate,
        stats,
        char_to_id,
        id_to_char,
        device,
    )
    probe_ids = torch.arange(
        96, device=device, dtype=torch.long
    ).view(1, -1) % len(id_to_char)
    with torch.inference_mode():
        x = model.glim_emb(probe_ids)
        for block in model.blocks[:-1]:
            x = block(x)
        zero_logits = model.head(
            last_block_hidden(
                model, x, zero_gate, stats, "aligned"
            )
        )
        original_logits = model(probe_ids)
        zero_start_max_abs = float(
            (zero_logits - original_logits).abs().max().cpu()
        )
    bpc_gains = [row["aligned_bpc_gain"] for row in seed_rows]
    causal_gaps = [
        row["aligned_minus_deranged_gain"] for row in seed_rows
    ]
    role_gains = [row["aligned_role_gain"] for row in seed_rows]
    repeat_delta = (
        candidate_generation["mean_trigram_repeat_rate"]
        - baseline_generation["mean_trigram_repeat_rate"]
    )
    unique_delta = (
        candidate_generation["mean_unique_character_ratio"]
        - baseline_generation["mean_unique_character_ratio"]
    )
    runtime_ratio = (
        candidate_generation["elapsed_seconds"]
        / max(baseline_generation["elapsed_seconds"], 1.0e-9)
    )
    gates = {
        "checkpoint_sha_exact": metadata["checkpoint_sha256"]
        == EXPECTED_CHECKPOINT_SHA256,
        "selected_windows_unknown_zero": (
            int((train_windows == 0).sum()) == 0
            and int((val_windows == 0).sum()) == 0
        ),
        "zero_start_logits_exact": zero_start_max_abs == 0.0,
        "parameter_count_exact_512": sum(
            parameter.numel() for parameter in primary_gate.parameters()
        )
        == 512,
        "inference_state_ratio_eq_1": True,
        "runtime_ratio_le_110": runtime_ratio <= 1.10,
        "bpc_gain_mean_ge_0005": float(np.mean(bpc_gains)) >= 0.005,
        "no_seed_bpc_regression_gt_0003": all(
            gain >= -0.003 for gain in bpc_gains
        ),
        "causal_gain_mean_ge_0003": float(np.mean(causal_gaps)) >= 0.003,
        "role_gain_mean_ge_002": float(np.mean(role_gains)) >= 0.02,
        "generation_repeat_delta_le_002": repeat_delta <= 0.02,
        "generation_unique_delta_ge_neg002": unique_delta >= -0.02,
    }
    numeric_passed = all(gates.values())
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "문맥 상태 변화량으로 마지막 RWKV의 현재 쓰기량을 "
            "조절하면 BPC 역할읽기 생성이 함께 좋아지는가"
        ),
        "claim_boundary": (
            "로컬 고정 자연문과 제한된 역할질의 판이다. 2G 전체나 "
            "장거리 의미 개선을 증명하지 않는다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "device": str(device),
        "verification": verification,
        "zero_start_logits_max_abs": zero_start_max_abs,
        "change_stats": {"mean": stats.mean, "std": stats.std},
        "corpus": {"path": str(corpus), **corpus_audit},
        "data": {
            "sequence_length": SEQ_LEN,
            "train_windows": len(train_windows),
            "validation_windows": len(val_windows),
        },
        "training": {
            "seeds": list(SEEDS),
            "steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "new_parameters": 512,
        },
        "seeds": seed_rows,
        "aggregate": {
            "baseline_bpc": zero_bpc["bpc"],
            "aligned_bpc_mean": float(
                np.mean(
                    [
                        row["aligned"]["validation"]["bpc"]
                        for row in seed_rows
                    ]
                )
            ),
            "history_deranged_bpc_mean": float(
                np.mean(
                    [
                        row["history_deranged"]["validation"]["bpc"]
                        for row in seed_rows
                    ]
                )
            ),
            "bpc_gain_mean": float(np.mean(bpc_gains)),
            "causal_gain_mean": float(np.mean(causal_gaps)),
            "baseline_role_accuracy_mean": float(
                np.mean(
                    [
                        row["zero"]["role"]["sealed_accuracy"]
                        for row in seed_rows
                    ]
                )
            ),
            "aligned_role_accuracy_mean": float(
                np.mean(
                    [
                        row["aligned"]["role"]["sealed_accuracy"]
                        for row in seed_rows
                    ]
                )
            ),
            "role_gain_mean": float(np.mean(role_gains)),
            "generation_repeat_delta": repeat_delta,
            "generation_unique_delta": unique_delta,
            "generation_runtime_ratio": runtime_ratio,
        },
        "generation": {
            "baseline": baseline_generation,
            "candidate": candidate_generation,
        },
        "gates": gates,
        "numeric_verdict": (
            "GLIM58A_NUMERIC_PASS"
            if numeric_passed
            else "GLIM58A_NUMERIC_FAIL"
        ),
        "webapp_visual_audit": "PENDING",
        "final_verdict": "PENDING_WEBAPP",
        "elapsed_seconds": time.time() - started,
    }
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    torch.save(
        {
            "experiment_name": EXPERIMENT_NAME,
            "checkpoint_sha256": metadata["checkpoint_sha256"],
            "gate_state_dict": primary_state,
            "change_stats": {"mean": stats.mean, "std": stats.std},
            "numeric_gates": gates,
            "numeric_passed": numeric_passed,
            "primary_seed": SEEDS[0],
        },
        sidecar,
    )
    for row in seed_rows:
        print(
            f"[SEED {row['seed']}] "
            f"base_bpc={row['zero']['validation']['bpc']:.6f} "
            f"aligned_bpc={row['aligned']['validation']['bpc']:.6f} "
            f"deranged_bpc={row['history_deranged']['validation']['bpc']:.6f} "
            f"bpc_gain={row['aligned_bpc_gain']:+.6f} "
            f"role_gain={row['aligned_role_gain']:+.4f}"
        )
    print(
        f"[AGGREGATE] bpc_gain={report['aggregate']['bpc_gain_mean']:+.6f} "
        f"causal_gain={report['aggregate']['causal_gain_mean']:+.6f} "
        f"role_gain={report['aggregate']['role_gain_mean']:+.4f} "
        f"repeat_delta={repeat_delta:+.4f} unique_delta={unique_delta:+.4f} "
        f"runtime_ratio={runtime_ratio:.3f}"
    )
    print(
        f"[VERDICT] {report['numeric_verdict']} "
        f"failed={[name for name, value in gates.items() if not value]}"
    )
    print(f"[SAVE] {output}")
    print(f"[SIDECAR] {sidecar}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="glim_50_finite_role_replay_2g_ep1.pt"
    )
    parser.add_argument("--corpus", default="glim_j_train.jsonl")
    parser.add_argument(
        "--output",
        default="glim_58a_event_change_rwkv_write_gate_results.json",
    )
    parser.add_argument(
        "--sidecar",
        default="glim_58a_event_change_rwkv_write_gate_sidecar.pt",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
