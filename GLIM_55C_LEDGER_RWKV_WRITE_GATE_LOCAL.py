#!/usr/bin/env python3
"""GLIM55C: use the passed role ledger to gate the last RWKV write."""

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

import GLIM_55B_NATURAL_LEDGER_HIDDEN_FEEDBACK_LOCAL as b
import GLIM_58A_EVENT_CHANGE_RWKV_WRITE_GATE_LOCAL as rwkv58
from GLIM_50_GENERATE_LOCAL import (
    block_step,
    choose_token,
    load_checkpoint,
    seed_everything,
    verify_full_step,
)


glim50 = b.glim50
p = b.p
q = b.q
ledger55 = b.ledger55
EXPERIMENT_NAME = "GLIM55C_LEDGER_RWKV_WRITE_GATE"
EXPECTED_CHECKPOINT_SHA256 = b.EXPECTED_CHECKPOINT_SHA256
EXPECTED_LEDGER_EXPERIMENT = b.EXPECTED_LEDGER_EXPERIMENT
SEEDS = (621, 622, 623)
SEQ_LEN = b.SEQ_LEN
TRAIN_WINDOWS = b.TRAIN_WINDOWS
VAL_WINDOWS = b.VAL_WINDOWS
TRAIN_STEPS = b.TRAIN_STEPS
BATCH_SIZE = b.BATCH_SIZE
LEARNING_RATE = b.LEARNING_RATE
ROLE_STEPS = b.ROLE_STEPS
ROLE_LR = b.ROLE_LR
GENERATION_PROMPTS = b.GENERATION_PROMPTS
GENERATION_LENGTH = b.GENERATION_LENGTH
LEDGER_SPAN = b.LEDGER_SPAN


class LedgerWriteGate(rwkv58.EventWriteGate):
    pass


def last_block_hidden(
    model: nn.Module,
    before_last: torch.Tensor,
    gate: LedgerWriteGate,
    score: torch.Tensor,
) -> torch.Tensor:
    last = model.blocks[-1]
    normalized = last.ln1(before_last)
    time_output = rwkv58.time_mix_with_write_gate(
        last.tm, normalized, gate, score
    )
    hidden = before_last + last.drop(time_output)
    hidden = hidden + last.drop(last.cm(last.ln2(hidden)))
    return hidden


@dataclass
class CachePack:
    before_last: torch.Tensor
    aligned_score: torch.Tensor
    time_deranged_score: torch.Tensor
    targets: torch.Tensor

    def __len__(self) -> int:
        return int(self.before_last.shape[0])


@torch.inference_mode()
def cache_windows(
    model: nn.Module,
    windows: torch.Tensor,
    id_to_char: dict[int, str],
    ledger: dict[str, float],
    lengths: Sequence[int],
    score_scale: float,
    device: torch.device,
) -> CachePack:
    raw = b.score_tensor(windows, id_to_char, ledger, lengths)
    aligned = (raw / max(score_scale, 1.0e-6)).clamp(-4.0, 4.0)
    deranged = torch.roll(aligned, shifts=(1, 17), dims=(0, 1))
    base_pack = rwkv58.cache_windows(model, windows, device)
    return CachePack(
        before_last=base_pack.before_last,
        aligned_score=aligned.half(),
        time_deranged_score=deranged.half(),
        targets=base_pack.targets,
    )


def select_score(pack: CachePack, mode: str) -> torch.Tensor:
    if mode == "aligned":
        return pack.aligned_score
    if mode == "time_deranged":
        return pack.time_deranged_score
    raise ValueError(mode)


@torch.inference_mode()
def evaluate_cached(
    model: nn.Module,
    gate: LedgerWriteGate,
    pack: CachePack,
    mode: str,
    device: torch.device,
) -> dict[str, float]:
    losses = []
    score_rows = select_score(pack, mode)
    for begin in range(0, len(pack), BATCH_SIZE):
        end = min(begin + BATCH_SIZE, len(pack))
        x = pack.before_last[begin:end].to(
            device=device, dtype=torch.float32
        )
        score = score_rows[begin:end].to(
            device=device, dtype=torch.float32
        )
        logits = model.head(last_block_hidden(model, x, gate, score))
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
    seed: int,
    mode: str,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    seed_everything(seed)
    gate = LedgerWriteGate().to(device)
    optimizer = torch.optim.AdamW(
        gate.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )
    generator = np.random.default_rng(seed + 24001)
    schedule = generator.integers(
        0, len(pack), size=(TRAIN_STEPS, BATCH_SIZE), dtype=np.int32
    )
    score_rows = select_score(pack, mode)
    history = []
    for step, raw_indices in enumerate(schedule, start=1):
        indices = torch.from_numpy(raw_indices).long()
        x = pack.before_last[indices].to(
            device=device, dtype=torch.float32
        )
        score = score_rows[indices].to(
            device=device, dtype=torch.float32
        )
        target = pack.targets[indices].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model.head(last_block_hidden(model, x, gate, score))
        loss = F.cross_entropy(logits.float().transpose(1, 2), target)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite ledger-write gradient")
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
    state: dict[str, torch.Tensor], device: torch.device
) -> LedgerWriteGate:
    gate = LedgerWriteGate().to(device)
    gate.load_state_dict(state, strict=True)
    gate.eval()
    return gate


@dataclass
class QueryPack:
    sequences: list[torch.Tensor]
    aligned_scores: list[torch.Tensor]
    ledger_deranged_scores: list[torch.Tensor]
    labels: torch.Tensor


@torch.inference_mode()
def cache_queries(
    model: nn.Module,
    rows: Sequence[q.QueryRow],
    char_to_id: dict[str, int],
    ledger: dict[str, float],
    deranged_ledger: dict[str, float],
    lengths: Sequence[int],
    score_scale: float,
    device: torch.device,
) -> QueryPack:
    sequences = []
    aligned_scores = []
    deranged_scores = []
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
        primary = b.trailing_ledger_scores(
            row.query, ledger, lengths
        )
        control = b.trailing_ledger_scores(
            row.query, deranged_ledger, lengths
        )
        aligned_scores.append(
            (
                torch.tensor(primary, dtype=torch.float32)
                / max(score_scale, 1.0e-6)
            ).clamp(-4.0, 4.0)
        )
        deranged_scores.append(
            (
                torch.tensor(control, dtype=torch.float32)
                / max(score_scale, 1.0e-6)
            ).clamp(-4.0, 4.0)
        )
        labels.append(row.role)
    return QueryPack(
        sequences=sequences,
        aligned_scores=aligned_scores,
        ledger_deranged_scores=deranged_scores,
        labels=torch.tensor(labels, dtype=torch.float32),
    )


def query_hidden(
    model: nn.Module,
    gate: LedgerWriteGate,
    pack: QueryPack,
    mode: str,
    device: torch.device,
) -> torch.Tensor:
    score_rows = (
        pack.aligned_scores
        if mode == "aligned"
        else pack.ledger_deranged_scores
        if mode == "ledger_deranged"
        else None
    )
    if score_rows is None:
        raise ValueError(mode)
    rows = []
    with torch.no_grad():
        for sequence, score in zip(pack.sequences, score_rows):
            x = sequence.unsqueeze(0).to(
                device=device, dtype=torch.float32
            )
            score_value = score.unsqueeze(0).to(device)
            hidden = last_block_hidden(
                model, x, gate, score_value
            )
            rows.append(hidden[0, -1].detach())
    return torch.stack(rows).clone()


def role_probe(
    model: nn.Module,
    gate: LedgerWriteGate,
    score_mode: str,
    train: QueryPack,
    sealed: QueryPack,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    train_x = query_hidden(
        model, gate, train, score_mode, device
    )
    sealed_x = query_hidden(
        model, gate, sealed, score_mode, device
    )
    train_y = train.labels.to(device)
    sealed_y = sealed.labels
    seed_everything(seed + 24101)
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
        train_prediction = (head(train_x).squeeze(-1) >= 0).float().cpu()
        sealed_prediction = (
            head(sealed_x).squeeze(-1) >= 0
        ).float().cpu()
    return {
        "train_accuracy": float(
            (train_prediction == train.labels).float().mean()
        ),
        "sealed_accuracy": float(
            (sealed_prediction == sealed_y).float().mean()
        ),
        "sealed_agent_accuracy": float(
            (
                sealed_prediction[sealed_y == 1]
                == sealed_y[sealed_y == 1]
            )
            .float()
            .mean()
        ),
        "sealed_patient_accuracy": float(
            (
                sealed_prediction[sealed_y == 0]
                == sealed_y[sealed_y == 0]
            )
            .float()
            .mean()
        ),
    }


def ledger_time_mix_step(
    tm: nn.Module,
    x_t: torch.Tensor,
    state,
    gate: LedgerWriteGate,
    score: torch.Tensor,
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
    else:
        previous_state, numerator, denominator = state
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
    factor = gate(score.view(score.shape[0], 1)).squeeze(1).to(
        work_dtype
    )
    effective_weight = weight * factor
    output = (
        numerator + effective_weight * value
    ) / (denominator + effective_weight + 1.0e-8)
    decay = torch.exp(
        torch.clamp(tm.w.to(work_dtype), max=tm.decay_w_max)
    ).view(1, -1)
    next_numerator = decay * numerator + effective_weight * value
    next_denominator = decay * denominator + effective_weight
    projected = tm.W_o((receptance * output).to(x_t.dtype))
    return projected, (x_work, next_numerator, next_denominator)


@torch.inference_mode()
def step_with_gate(
    model: nn.Module,
    gate: LedgerWriteGate,
    token_ids: torch.Tensor,
    score: torch.Tensor,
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
    time_output, next_state = ledger_time_mix_step(
        last.tm, last.ln1(x_t), states[-1], gate, score
    )
    x_t = x_t + last.drop(time_output)
    x_t = x_t + last.drop(last.cm(last.ln2(x_t)))
    next_states.append(next_state)
    return model.head(x_t), next_states


@torch.inference_mode()
def generate_with_gate(
    model: nn.Module,
    gate: LedgerWriteGate,
    prompt: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    ledger: dict[str, float],
    lengths: Sequence[int],
    score_scale: float,
    device: torch.device,
    max_new: int,
    temperature: float,
    top_k: int,
    seed: int,
) -> str:
    seed_everything(seed)
    states = None
    logits = None
    history = ""
    prompt_ids = [char_to_id.get(character, 0) for character in prompt]
    if not prompt_ids:
        prompt_ids = [char_to_id.get(" ", 0)]
    for character, token_id in zip(prompt, prompt_ids):
        history = (history + character)[-LEDGER_SPAN:]
        raw, _ = ledger55.score_query(history, ledger, lengths)
        score = torch.tensor(
            [max(-4.0, min(4.0, raw / max(score_scale, 1.0e-6)))],
            device=device,
        )
        token = torch.tensor([[token_id]], device=device)
        logits, states = step_with_gate(
            model, gate, token, score, states
        )
    generated = []
    for _ in range(max_new):
        selected = choose_token(logits[0], temperature, top_k)
        character = id_to_char.get(selected, "<UNK>")
        generated.append(character)
        history = (history + character)[-LEDGER_SPAN:]
        raw, _ = ledger55.score_query(history, ledger, lengths)
        score = torch.tensor(
            [max(-4.0, min(4.0, raw / max(score_scale, 1.0e-6)))],
            device=device,
        )
        token = torch.tensor([[selected]], device=device)
        logits, states = step_with_gate(
            model, gate, token, score, states
        )
    return "".join(generated)


def generation_audit(
    model: nn.Module,
    gate: LedgerWriteGate,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    ledger: dict[str, float],
    lengths: Sequence[int],
    score_scale: float,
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
                prompt,
                char_to_id,
                id_to_char,
                ledger,
                lengths,
                score_scale,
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
    ledger_path = Path(args.ledger_sidecar).resolve()
    corpus = Path(args.corpus).resolve()
    output = Path(args.output).resolve()
    sidecar = Path(args.sidecar).resolve()
    device = torch.device(args.device)
    model, metadata, char_to_id, id_to_char = load_checkpoint(
        checkpoint, device
    )
    if metadata["checkpoint_sha256"] != EXPECTED_CHECKPOINT_SHA256:
        raise AssertionError("checkpoint SHA mismatch")
    ledger_payload = torch.load(
        ledger_path, map_location="cpu", weights_only=False
    )
    if ledger_payload.get("experiment_name") != EXPECTED_LEDGER_EXPERIMENT:
        raise AssertionError("ledger identity mismatch")
    ledger = dict(ledger_payload["ledger"])
    lengths = tuple(ledger_payload["fragment_lengths"])
    deranged_ledger = b.permuted_ledger(ledger)
    model.requires_grad_(False).float().eval()
    verification = verify_full_step(model, len(id_to_char), device)
    train_ids, val_ids, corpus_audit = p.load_local_corpus(
        corpus, char_to_id, 6201
    )
    train_windows = p.fixed_windows(train_ids, TRAIN_WINDOWS, 6202)
    val_windows = p.fixed_windows(val_ids, VAL_WINDOWS, 6203)
    train_raw = b.score_tensor(
        train_windows, id_to_char, ledger, lengths
    )
    score_scale = float(
        train_raw.std(unbiased=False).clamp_min(1.0e-6)
    )
    train_cache = cache_windows(
        model,
        train_windows,
        id_to_char,
        ledger,
        lengths,
        score_scale,
        device,
    )
    val_cache = cache_windows(
        model,
        val_windows,
        id_to_char,
        ledger,
        lengths,
        score_scale,
        device,
    )
    train_queries = cache_queries(
        model,
        q.build_query_rows("train", q.a.d.TRAIN_FAMILIES),
        char_to_id,
        ledger,
        deranged_ledger,
        lengths,
        score_scale,
        device,
    )
    sealed_queries = cache_queries(
        model,
        q.build_query_rows("sealed", q.a.d.SEALED_FAMILIES),
        char_to_id,
        ledger,
        deranged_ledger,
        lengths,
        score_scale,
        device,
    )
    zero_gate = load_gate(LedgerWriteGate().state_dict(), device)
    zero_bpc = evaluate_cached(
        model, zero_gate, val_cache, "aligned", device
    )
    seed_rows = []
    primary_state = None
    for seed in SEEDS:
        aligned_state, aligned_training = train_gate(
            model, train_cache, seed, "aligned", device
        )
        deranged_state, deranged_training = train_gate(
            model, train_cache, seed, "time_deranged", device
        )
        aligned_gate = load_gate(aligned_state, device)
        deranged_gate = load_gate(deranged_state, device)
        aligned_bpc = evaluate_cached(
            model, aligned_gate, val_cache, "aligned", device
        )
        deranged_bpc = evaluate_cached(
            model,
            deranged_gate,
            val_cache,
            "time_deranged",
            device,
        )
        zero_role = role_probe(
            model,
            zero_gate,
            "aligned",
            train_queries,
            sealed_queries,
            seed,
            device,
        )
        aligned_role = role_probe(
            model,
            aligned_gate,
            "aligned",
            train_queries,
            sealed_queries,
            seed,
            device,
        )
        control_role = role_probe(
            model,
            aligned_gate,
            "ledger_deranged",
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
                "time_deranged": {
                    "validation": deranged_bpc,
                    "training": deranged_training,
                },
                "ledger_deranged": {"role": control_role},
                "aligned_bpc_gain": aligned_gain,
                "time_deranged_bpc_gain": deranged_gain,
                "aligned_minus_time_deranged_gain": (
                    aligned_gain - deranged_gain
                ),
                "aligned_role_gain": (
                    aligned_role["sealed_accuracy"]
                    - zero_role["sealed_accuracy"]
                ),
                "aligned_minus_ledger_deranged_role": (
                    aligned_role["sealed_accuracy"]
                    - control_role["sealed_accuracy"]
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
        char_to_id,
        id_to_char,
        ledger,
        lengths,
        score_scale,
        device,
    )
    candidate_generation = generation_audit(
        model,
        primary_gate,
        char_to_id,
        id_to_char,
        ledger,
        lengths,
        score_scale,
        device,
    )
    probe_ids = torch.arange(
        96, device=device, dtype=torch.long
    ).view(1, -1) % len(id_to_char)
    with torch.inference_mode():
        x = model.glim_emb(probe_ids)
        for block in model.blocks[:-1]:
            x = block(x)
        active_score = torch.ones(
            x.shape[:2], device=device, dtype=x.dtype
        )
        zero_logits = model.head(
            last_block_hidden(model, x, zero_gate, active_score)
        )
        zero_start_max_abs = float(
            (zero_logits - model(probe_ids)).abs().max().cpu()
        )
    bpc_gains = [row["aligned_bpc_gain"] for row in seed_rows]
    causal_gaps = [
        row["aligned_minus_time_deranged_gain"] for row in seed_rows
    ]
    role_gains = [row["aligned_role_gain"] for row in seed_rows]
    semantic_role_gaps = [
        row["aligned_minus_ledger_deranged_role"]
        for row in seed_rows
    ]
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
    train_coverage = float(
        (train_cache.aligned_score != 0).float().mean()
    )
    val_coverage = float(
        (val_cache.aligned_score != 0).float().mean()
    )
    direct_role_accuracy = float(
        (
            torch.tensor(
                [score[-1] for score in sealed_queries.aligned_scores]
            )
            >= 0
        )
        .eq(sealed_queries.labels.bool())
        .float()
        .mean()
    )
    gates = {
        "checkpoint_sha_exact": metadata["checkpoint_sha256"]
        == EXPECTED_CHECKPOINT_SHA256,
        "ledger_identity_exact": ledger_payload["experiment_name"]
        == EXPECTED_LEDGER_EXPERIMENT,
        "selected_windows_unknown_zero": (
            int((train_windows == 0).sum()) == 0
            and int((val_windows == 0).sum()) == 0
        ),
        "zero_start_logits_exact": zero_start_max_abs == 0.0,
        "parameter_count_exact_512": sum(
            parameter.numel() for parameter in primary_gate.parameters()
        )
        == 512,
        "coverage_between_010_and_098": (
            0.10 <= train_coverage <= 0.98
            and 0.10 <= val_coverage <= 0.98
        ),
        "direct_ledger_role_ge_085": direct_role_accuracy >= 0.85,
        "bpc_gain_mean_ge_0005": float(np.mean(bpc_gains)) >= 0.005,
        "no_seed_bpc_regression_gt_0003": all(
            gain >= -0.003 for gain in bpc_gains
        ),
        "causal_gain_mean_ge_0003": float(np.mean(causal_gaps)) >= 0.003,
        "role_gain_mean_ge_002": float(np.mean(role_gains)) >= 0.02,
        "semantic_role_gap_mean_ge_005": (
            float(np.mean(semantic_role_gaps)) >= 0.05
        ),
        "generation_repeat_delta_le_002": repeat_delta <= 0.02,
        "generation_unique_delta_ge_neg002": unique_delta >= -0.02,
        "runtime_ratio_le_110": runtime_ratio <= 1.10,
    }
    numeric_passed = all(gates.values())
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "55A 장부점수로 마지막 RWKV 현재 쓰기량을 조절하면 "
            "BPC 역할읽기 생성이 함께 좋아지는가"
        ),
        "claim_boundary": (
            "24글자 지역 장부의 로컬 자연문 환류 판이다. 2G 전체나 "
            "장거리 의미 이해를 증명하지 않는다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "ledger_sidecar": str(ledger_path),
        "device": str(device),
        "verification": verification,
        "zero_start_logits_max_abs": zero_start_max_abs,
        "corpus": {"path": str(corpus), **corpus_audit},
        "ledger": {
            "entries": len(ledger),
            "fragment_lengths": list(lengths),
            "span": LEDGER_SPAN,
            "score_scale": score_scale,
            "train_coverage": train_coverage,
            "validation_coverage": val_coverage,
            "sealed_direct_role_accuracy": direct_role_accuracy,
        },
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
            "time_deranged_bpc_mean": float(
                np.mean(
                    [
                        row["time_deranged"]["validation"]["bpc"]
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
            "semantic_role_gap_mean": float(
                np.mean(semantic_role_gaps)
            ),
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
            "GLIM55C_NUMERIC_PASS"
            if numeric_passed
            else "GLIM55C_NUMERIC_FAIL"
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
            "ledger_experiment": ledger_payload["experiment_name"],
            "ledger": ledger,
            "fragment_lengths": lengths,
            "ledger_span": LEDGER_SPAN,
            "score_scale": score_scale,
            "gate_state_dict": primary_state,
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
            f"deranged_bpc={row['time_deranged']['validation']['bpc']:.6f} "
            f"bpc_gain={row['aligned_bpc_gain']:+.6f} "
            f"role_gain={row['aligned_role_gain']:+.4f} "
            f"semantic_role_gap="
            f"{row['aligned_minus_ledger_deranged_role']:+.4f}"
        )
    print(
        f"[AGGREGATE] bpc_gain={report['aggregate']['bpc_gain_mean']:+.6f} "
        f"causal_gain={report['aggregate']['causal_gain_mean']:+.6f} "
        f"role_gain={report['aggregate']['role_gain_mean']:+.4f} "
        f"semantic_role_gap="
        f"{report['aggregate']['semantic_role_gap_mean']:+.4f} "
        f"repeat_delta={repeat_delta:+.4f} unique_delta={unique_delta:+.4f}"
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
    parser.add_argument(
        "--ledger-sidecar",
        default="glim_55a_finite_ngram_role_ledger_sidecar.pt",
    )
    parser.add_argument("--corpus", default="glim_j_train.jsonl")
    parser.add_argument(
        "--output",
        default="glim_55c_ledger_rwkv_write_gate_results.json",
    )
    parser.add_argument(
        "--sidecar",
        default="glim_55c_ledger_rwkv_write_gate_sidecar.pt",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
