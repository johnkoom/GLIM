#!/usr/bin/env python3
"""GLIM55B: feed the passed finite role ledger into GLIM50 hidden states."""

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

import GLIM_55A_FINITE_NGRAM_ROLE_EVIDENCE_LEDGER_LOCAL as ledger55
import GLIM_58A_EVENT_CHANGE_RWKV_WRITE_GATE_LOCAL as helper
from GLIM_50_GENERATE_LOCAL import (
    block_step,
    choose_token,
    load_checkpoint,
    seed_everything,
    verify_full_step,
)


glim50 = helper.glim50
p = helper.p
q = helper.q
EXPERIMENT_NAME = "GLIM55B_NATURAL_LEDGER_HIDDEN_FEEDBACK"
EXPECTED_CHECKPOINT_SHA256 = helper.EXPECTED_CHECKPOINT_SHA256
EXPECTED_LEDGER_EXPERIMENT = ledger55.EXPERIMENT_NAME
SEEDS = (611, 612, 613)
SEQ_LEN = helper.SEQ_LEN
TRAIN_WINDOWS = helper.TRAIN_WINDOWS
VAL_WINDOWS = helper.VAL_WINDOWS
TRAIN_STEPS = helper.TRAIN_STEPS
BATCH_SIZE = helper.BATCH_SIZE
LEARNING_RATE = 1.0e-2
ROLE_STEPS = helper.ROLE_STEPS
ROLE_LR = helper.ROLE_LR
GENERATION_PROMPTS = helper.GENERATION_PROMPTS
GENERATION_LENGTH = helper.GENERATION_LENGTH
LEDGER_SPAN = 24


class LedgerFeedback(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.direction = nn.Parameter(torch.zeros(glim50.HIDDEN))

    def forward(
        self, hidden: torch.Tensor, score: torch.Tensor
    ) -> torch.Tensor:
        return hidden + score.unsqueeze(-1) * self.direction.view(
            *((1,) * score.ndim), -1
        )


def permuted_ledger(
    ledger: dict[str, float], seed: int = 6155
) -> dict[str, float]:
    keys = sorted(ledger)
    values = np.asarray([ledger[key] for key in keys], dtype=np.float64)
    order = np.random.default_rng(seed).permutation(len(values))
    return {key: float(values[index]) for key, index in zip(keys, order)}


def trailing_ledger_scores(
    text: str,
    ledger: dict[str, float],
    lengths: Sequence[int],
    span: int = LEDGER_SPAN,
) -> list[float]:
    scores = []
    for end in range(1, len(text) + 1):
        window = text[max(0, end - span) : end]
        value, _ = ledger55.score_query(window, ledger, lengths)
        scores.append(value)
    return scores


def score_tensor(
    windows: torch.Tensor,
    id_to_char: dict[int, str],
    ledger: dict[str, float],
    lengths: Sequence[int],
) -> torch.Tensor:
    rows = []
    for row in windows.tolist():
        text = "".join(
            id_to_char.get(int(token), "") for token in row[:-1]
        )
        rows.append(
            trailing_ledger_scores(text, ledger, lengths)
        )
    return torch.tensor(rows, dtype=torch.float32)


@dataclass
class CachePack:
    hidden: torch.Tensor
    aligned_score: torch.Tensor
    time_deranged_score: torch.Tensor
    targets: torch.Tensor

    def __len__(self) -> int:
        return int(self.hidden.shape[0])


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
    raw_score = score_tensor(windows, id_to_char, ledger, lengths)
    aligned = torch.tanh(raw_score / max(score_scale, 1.0e-6))
    deranged = torch.roll(aligned, shifts=(1, 17), dims=(0, 1))
    hidden_rows = []
    target_rows = []
    for begin in range(0, len(windows), BATCH_SIZE):
        rows = windows[begin : begin + BATCH_SIZE].to(device)
        hidden_rows.append(
            model.hidden(rows[:, :-1]).half().cpu()
        )
        target_rows.append(rows[:, 1:].cpu())
    return CachePack(
        hidden=torch.cat(hidden_rows),
        aligned_score=aligned.half(),
        time_deranged_score=deranged.half(),
        targets=torch.cat(target_rows),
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
    feedback: LedgerFeedback,
    pack: CachePack,
    mode: str,
    device: torch.device,
) -> dict[str, float]:
    losses = []
    scores = select_score(pack, mode)
    for begin in range(0, len(pack), BATCH_SIZE):
        end = min(begin + BATCH_SIZE, len(pack))
        hidden = pack.hidden[begin:end].to(
            device=device, dtype=torch.float32
        )
        score = scores[begin:end].to(
            device=device, dtype=torch.float32
        )
        logits = model.head(feedback(hidden, score))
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


def train_feedback(
    model: nn.Module,
    pack: CachePack,
    seed: int,
    mode: str,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    seed_everything(seed)
    feedback = LedgerFeedback().to(device)
    optimizer = torch.optim.AdamW(
        feedback.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )
    generator = np.random.default_rng(seed + 23001)
    schedule = generator.integers(
        0, len(pack), size=(TRAIN_STEPS, BATCH_SIZE), dtype=np.int32
    )
    scores = select_score(pack, mode)
    history = []
    for step, raw_indices in enumerate(schedule, start=1):
        indices = torch.from_numpy(raw_indices).long()
        hidden = pack.hidden[indices].to(
            device=device, dtype=torch.float32
        )
        score = scores[indices].to(
            device=device, dtype=torch.float32
        )
        target = pack.targets[indices].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model.head(feedback(hidden, score))
        loss = F.cross_entropy(logits.float().transpose(1, 2), target)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(
            feedback.parameters(), 1.0
        )
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite ledger feedback gradient")
        optimizer.step()
        if step in {1, 30, 60, 120, TRAIN_STEPS}:
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "gradient": float(gradient.detach().cpu()),
                    "direction_norm": float(
                        feedback.direction.norm().detach().cpu()
                    ),
                }
            )
    state = {
        name: value.detach().cpu().clone()
        for name, value in feedback.state_dict().items()
    }
    return state, {
        "mode": mode,
        "steps": TRAIN_STEPS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "history": history,
    }


def load_feedback(
    state: dict[str, torch.Tensor], device: torch.device
) -> LedgerFeedback:
    feedback = LedgerFeedback().to(device)
    feedback.load_state_dict(state, strict=True)
    feedback.eval()
    return feedback


@dataclass
class QueryPack:
    hidden: torch.Tensor
    aligned_score: torch.Tensor
    ledger_deranged_score: torch.Tensor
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
    hidden_rows = []
    aligned = []
    deranged = []
    labels = []
    for row in rows:
        ids = torch.tensor(
            [[char_to_id.get(character, 0) for character in row.query]],
            device=device,
            dtype=torch.long,
        )
        hidden_rows.append(model.hidden(ids)[0, -1].float().cpu())
        primary, _ = ledger55.score_query(row.query, ledger, lengths)
        control, _ = ledger55.score_query(
            row.query, deranged_ledger, lengths
        )
        aligned.append(math.tanh(primary / max(score_scale, 1.0e-6)))
        deranged.append(math.tanh(control / max(score_scale, 1.0e-6)))
        labels.append(row.role)
    return QueryPack(
        hidden=torch.stack(hidden_rows),
        aligned_score=torch.tensor(aligned, dtype=torch.float32),
        ledger_deranged_score=torch.tensor(
            deranged, dtype=torch.float32
        ),
        labels=torch.tensor(labels, dtype=torch.float32),
    )


def role_probe(
    feedback: LedgerFeedback,
    score_mode: str,
    train: QueryPack,
    sealed: QueryPack,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    def representation(pack: QueryPack) -> torch.Tensor:
        if score_mode == "aligned":
            score = pack.aligned_score
        elif score_mode == "ledger_deranged":
            score = pack.ledger_deranged_score
        else:
            raise ValueError(score_mode)
        with torch.no_grad():
            return feedback(
                pack.hidden.to(device),
                score.to(device),
            ).detach().clone()

    train_x = representation(train)
    sealed_x = representation(sealed)
    train_y = train.labels.to(device)
    sealed_y = sealed.labels
    seed_everything(seed + 23101)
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


@torch.inference_mode()
def step_with_feedback(
    model: nn.Module,
    feedback: LedgerFeedback,
    token_ids: torch.Tensor,
    states,
    text_history: str,
    ledger: dict[str, float],
    lengths: Sequence[int],
    score_scale: float,
) -> tuple[torch.Tensor, list[Any], str]:
    x_t = model.glim_emb(token_ids).squeeze(1)
    if states is None:
        states = [None] * len(model.blocks)
    next_states = []
    for block, state in zip(model.blocks, states):
        x_t, next_state = block_step(block, x_t, state)
        next_states.append(next_state)
    current_text = text_history[-LEDGER_SPAN:]
    score, _ = ledger55.score_query(
        current_text, ledger, lengths
    )
    normalized = math.tanh(score / max(score_scale, 1.0e-6))
    score_tensor_value = torch.full(
        (x_t.shape[0],),
        normalized,
        device=x_t.device,
        dtype=x_t.dtype,
    )
    return (
        model.head(feedback(x_t, score_tensor_value)),
        next_states,
        current_text,
    )


@torch.inference_mode()
def generate_with_feedback(
    model: nn.Module,
    feedback: LedgerFeedback,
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
        token = torch.tensor([[token_id]], device=device)
        logits, states, _ = step_with_feedback(
            model,
            feedback,
            token,
            states,
            history,
            ledger,
            lengths,
            score_scale,
        )
    generated = []
    for _ in range(max_new):
        selected = choose_token(logits[0], temperature, top_k)
        character = id_to_char.get(selected, "<UNK>")
        generated.append(character)
        history = (history + character)[-LEDGER_SPAN:]
        token = torch.tensor([[selected]], device=device)
        logits, states, _ = step_with_feedback(
            model,
            feedback,
            token,
            states,
            history,
            ledger,
            lengths,
            score_scale,
        )
    return "".join(generated)


def generation_audit(
    model: nn.Module,
    feedback: LedgerFeedback,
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
            continuation = generate_with_feedback(
                model,
                feedback,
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
    if (
        ledger_payload.get("checkpoint_sha256")
        != EXPECTED_CHECKPOINT_SHA256
    ):
        raise AssertionError("ledger source checkpoint mismatch")
    ledger = dict(ledger_payload["ledger"])
    lengths = tuple(ledger_payload["fragment_lengths"])
    deranged_ledger = permuted_ledger(ledger)
    model.requires_grad_(False).float().eval()
    verification = verify_full_step(model, len(id_to_char), device)
    train_ids, val_ids, corpus_audit = p.load_local_corpus(
        corpus, char_to_id, 6101
    )
    train_windows = p.fixed_windows(train_ids, TRAIN_WINDOWS, 6102)
    val_windows = p.fixed_windows(val_ids, VAL_WINDOWS, 6103)
    train_raw = score_tensor(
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
    zero_feedback = load_feedback(
        LedgerFeedback().state_dict(), device
    )
    zero_bpc = evaluate_cached(
        model, zero_feedback, val_cache, "aligned", device
    )
    seed_rows = []
    primary_state = None
    for seed in SEEDS:
        aligned_state, aligned_training = train_feedback(
            model, train_cache, seed, "aligned", device
        )
        deranged_state, deranged_training = train_feedback(
            model, train_cache, seed, "time_deranged", device
        )
        aligned_feedback = load_feedback(aligned_state, device)
        deranged_feedback = load_feedback(deranged_state, device)
        aligned_bpc = evaluate_cached(
            model, aligned_feedback, val_cache, "aligned", device
        )
        deranged_bpc = evaluate_cached(
            model,
            deranged_feedback,
            val_cache,
            "time_deranged",
            device,
        )
        zero_role = role_probe(
            zero_feedback,
            "aligned",
            train_queries,
            sealed_queries,
            seed,
            device,
        )
        aligned_role = role_probe(
            aligned_feedback,
            "aligned",
            train_queries,
            sealed_queries,
            seed,
            device,
        )
        ledger_control_role = role_probe(
            aligned_feedback,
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
                "ledger_deranged": {"role": ledger_control_role},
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
                    - ledger_control_role["sealed_accuracy"]
                ),
            }
        )
        if seed == SEEDS[0]:
            primary_state = aligned_state
    if primary_state is None:
        raise AssertionError("primary state missing")
    primary_feedback = load_feedback(primary_state, device)
    baseline_generation = generation_audit(
        model,
        zero_feedback,
        char_to_id,
        id_to_char,
        ledger,
        lengths,
        score_scale,
        device,
    )
    candidate_generation = generation_audit(
        model,
        primary_feedback,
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
        probe_hidden = model.hidden(probe_ids)
        zero_logits = model.head(
            zero_feedback(
                probe_hidden,
                torch.zeros(
                    probe_hidden.shape[:2],
                    device=device,
                    dtype=probe_hidden.dtype,
                ),
            )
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
            (sealed_queries.aligned_score >= 0).float()
            == sealed_queries.labels
        )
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
            parameter.numel()
            for parameter in primary_feedback.parameters()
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
            "55A 유한 연결장부를 자연문에서 읽어 GLIM50 숨은상태에 "
            "한 방향으로 되먹이면 BPC 역할읽기 생성이 함께 좋아지는가"
        ),
        "claim_boundary": (
            "24글자 지역 장부의 로컬 자연문 환류 판이다. 2G 전체나 "
            "장거리 의미 이해를 증명하지 않는다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "ledger_sidecar": str(ledger_path),
        "ledger_experiment": ledger_payload["experiment_name"],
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
            "GLIM55B_NUMERIC_PASS"
            if numeric_passed
            else "GLIM55B_NUMERIC_FAIL"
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
            "feedback_state_dict": primary_state,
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
        default="glim_55b_natural_ledger_hidden_feedback_results.json",
    )
    parser.add_argument(
        "--sidecar",
        default="glim_55b_natural_ledger_hidden_feedback_sidecar.pt",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
