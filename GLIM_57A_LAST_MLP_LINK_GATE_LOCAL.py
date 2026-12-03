#!/usr/bin/env python3
"""GLIM57A: use short GLIM-frame links only to gate the existing last MLP.

Unlike GLIM56A, the reversible current frame and the input projection are never
changed.  A 175-parameter scalar gate scales the already-computed channel-mix
residual in the final RWKV block.  Zero gate is exactly GLIM50.
"""

from __future__ import annotations

import argparse
import gc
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

import GLIM_56A_FRAME_THREE_BEAT_LINK_MIX_LOCAL as p
from GLIM_50_GENERATE_LOCAL import (
    block_step,
    choose_token,
    load_checkpoint,
    seed_everything,
    time_mix_step,
    verify_full_step,
)


glim50 = p.glim50
q = p.q
EXPERIMENT_NAME = "GLIM57A_LAST_MLP_LINK_GATE"
EXPECTED_CHECKPOINT_SHA256 = p.EXPECTED_CHECKPOINT_SHA256
SEEDS = (581, 582, 583)
DELAYS = p.DELAYS
SEQ_LEN = p.SEQ_LEN
TRAIN_WINDOWS = p.TRAIN_WINDOWS
VAL_WINDOWS = p.VAL_WINDOWS
TRAIN_STEPS = p.TRAIN_STEPS
BATCH_SIZE = p.BATCH_SIZE
LEARNING_RATE = 1.0e-2
ROLE_STEPS = p.ROLE_STEPS
ROLE_LR = p.ROLE_LR
GENERATION_PROMPTS = p.GENERATION_PROMPTS
GENERATION_LENGTH = p.GENERATION_LENGTH


class LastMLPLinkGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(
            len(DELAYS) * glim50.STRUCT_DIM, 1
        )
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, link_features: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.projection(link_features)).squeeze(-1)


def link_features(
    frames: torch.Tensor, mode: str
) -> torch.Tensor:
    if mode not in {"aligned", "history_deranged"}:
        raise ValueError(mode)
    rows = []
    batch, length, _ = frames.shape
    for row, delay in enumerate(DELAYS):
        if mode == "aligned":
            previous = torch.zeros_like(frames)
            previous[:, delay:] = frames[:, :-delay]
        else:
            previous = torch.roll(
                frames,
                shifts=(1 + row, 17 + delay * 11),
                dims=(0, 1),
            )
        centered = (1.0 - torch.abs(frames - previous)) * 2.0 - 1.0
        valid = torch.ones(
            batch, length, 1, device=frames.device, dtype=frames.dtype
        )
        valid[:, :delay] = 0.0
        rows.append(centered * valid)
    return torch.cat(rows, dim=-1)


@dataclass
class CachePack:
    base_hidden: torch.Tensor
    mlp_residual: torch.Tensor
    aligned_links: torch.Tensor
    deranged_links: torch.Tensor
    targets: torch.Tensor

    def __len__(self) -> int:
        return int(self.base_hidden.shape[0])


@torch.inference_mode()
def cache_windows(
    model: nn.Module,
    windows: torch.Tensor,
    device: torch.device,
) -> CachePack:
    base_rows = []
    residual_rows = []
    aligned_rows = []
    deranged_rows = []
    target_rows = []
    last = model.blocks[-1]
    for begin in range(0, len(windows), BATCH_SIZE):
        rows = windows[begin : begin + BATCH_SIZE].to(device)
        ids = rows[:, :-1]
        frames = model.glim_emb.struct_table[ids]
        x = model.glim_emb.net(frames)
        for block in model.blocks[:-1]:
            x = block(x)
        x = x + last.drop(last.tm(last.ln1(x)))
        mlp_residual = last.drop(last.cm(last.ln2(x)))
        base_hidden = x + mlp_residual
        base_rows.append(base_hidden.half().cpu())
        residual_rows.append(mlp_residual.half().cpu())
        aligned_rows.append(link_features(frames, "aligned").half().cpu())
        deranged_rows.append(
            link_features(frames, "history_deranged").half().cpu()
        )
        target_rows.append(rows[:, 1:].cpu())
    return CachePack(
        base_hidden=torch.cat(base_rows),
        mlp_residual=torch.cat(residual_rows),
        aligned_links=torch.cat(aligned_rows),
        deranged_links=torch.cat(deranged_rows),
        targets=torch.cat(target_rows),
    )


def select_links(pack: CachePack, mode: str) -> torch.Tensor:
    if mode == "aligned":
        return pack.aligned_links
    if mode == "history_deranged":
        return pack.deranged_links
    raise ValueError(mode)


@torch.inference_mode()
def evaluate_cached(
    model: nn.Module,
    gate: LastMLPLinkGate,
    pack: CachePack,
    mode: str,
    device: torch.device,
) -> dict[str, float]:
    losses = []
    links = select_links(pack, mode)
    for begin in range(0, len(pack), BATCH_SIZE):
        end = min(begin + BATCH_SIZE, len(pack))
        base = pack.base_hidden[begin:end].to(
            device=device, dtype=torch.float32
        )
        residual = pack.mlp_residual[begin:end].to(
            device=device, dtype=torch.float32
        )
        feature = links[begin:end].to(device=device, dtype=torch.float32)
        scale = gate(feature).unsqueeze(-1)
        hidden = base + scale * residual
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
    seed: int,
    mode: str,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    seed_everything(seed)
    gate = LastMLPLinkGate().to(device)
    optimizer = torch.optim.AdamW(
        gate.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )
    generator = np.random.default_rng(seed + 20001)
    schedule = generator.integers(
        0, len(pack), size=(TRAIN_STEPS, BATCH_SIZE), dtype=np.int32
    )
    links = select_links(pack, mode)
    history = []
    for step, raw_indices in enumerate(schedule, start=1):
        indices = torch.from_numpy(raw_indices).long()
        base = pack.base_hidden[indices].to(
            device=device, dtype=torch.float32
        )
        residual = pack.mlp_residual[indices].to(
            device=device, dtype=torch.float32
        )
        feature = links[indices].to(device=device, dtype=torch.float32)
        target = pack.targets[indices].to(device)
        optimizer.zero_grad(set_to_none=True)
        scale = gate(feature).unsqueeze(-1)
        logits = model.head(base + scale * residual)
        loss = F.cross_entropy(
            logits.float().transpose(1, 2), target
        )
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite last-MLP gate gradient")
        optimizer.step()
        if step in {1, 30, 60, 120, TRAIN_STEPS}:
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "gradient": float(gradient.detach().cpu()),
                    "gate_abs_mean": float(
                        scale.abs().mean().detach().cpu()
                    ),
                    "gate_abs_max": float(
                        scale.abs().max().detach().cpu()
                    ),
                }
            )
    state = {
        name: value.detach().cpu().clone()
        for name, value in gate.state_dict().items()
    }
    del gate, optimizer
    return state, {
        "mode": mode,
        "steps": TRAIN_STEPS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "history": history,
    }


def load_gate(
    state: dict[str, torch.Tensor], device: torch.device
) -> LastMLPLinkGate:
    gate = LastMLPLinkGate().to(device)
    gate.load_state_dict(state, strict=True)
    gate.eval()
    return gate


@torch.inference_mode()
def query_components(
    model: nn.Module,
    rows: Sequence[q.QueryRow],
    char_to_id: dict[str, int],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    bases = []
    residuals = []
    aligned = []
    deranged = []
    labels = []
    last = model.blocks[-1]
    for row in rows:
        ids = torch.tensor(
            [[char_to_id.get(character, 0) for character in row.query]],
            device=device,
            dtype=torch.long,
        )
        frames = model.glim_emb.struct_table[ids]
        x = model.glim_emb.net(frames)
        for block in model.blocks[:-1]:
            x = block(x)
        x = x + last.drop(last.tm(last.ln1(x)))
        residual = last.drop(last.cm(last.ln2(x)))
        bases.append((x + residual)[0, -1].float().cpu())
        residuals.append(residual[0, -1].float().cpu())
        aligned.append(link_features(frames, "aligned")[0, -1].float().cpu())
        deranged.append(
            link_features(frames, "history_deranged")[0, -1].float().cpu()
        )
        labels.append(row.role)
    return {
        "base": torch.stack(bases),
        "residual": torch.stack(residuals),
        "aligned": torch.stack(aligned),
        "history_deranged": torch.stack(deranged),
        "labels": torch.tensor(labels, dtype=torch.float32),
    }


def role_probe(
    gate: LastMLPLinkGate,
    mode: str,
    train: dict[str, torch.Tensor],
    sealed: dict[str, torch.Tensor],
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    def hidden(pack: dict[str, torch.Tensor]) -> torch.Tensor:
        base = pack["base"].to(device)
        residual = pack["residual"].to(device)
        links = pack[mode].to(device)
        with torch.inference_mode():
            value = base + gate(links).unsqueeze(-1) * residual
        # query_components was created under inference_mode; make a regular
        # tensor so the downstream linear probe may save it for backward.
        return value.detach().clone()

    train_x = hidden(train)
    sealed_x = hidden(sealed)
    train_y = train["labels"].to(device)
    sealed_y = sealed["labels"]
    seed_everything(seed + 20101)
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
    result = {
        "train_accuracy": float(
            (train_predictions == train["labels"]).float().mean()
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
    del head, optimizer, train_x, sealed_x
    return result


@torch.inference_mode()
def step_with_gate(
    model: nn.Module,
    gate: LastMLPLinkGate,
    token_ids: torch.Tensor,
    states,
    frame_history: list[torch.Tensor],
) -> tuple[torch.Tensor, list[Any], list[torch.Tensor]]:
    current = model.glim_emb.struct_table[token_ids].squeeze(1)
    x_t = model.glim_emb.net(current.unsqueeze(1)).squeeze(1)
    if states is None:
        states = [None] * len(model.blocks)
    next_states = []
    for block, state in zip(model.blocks[:-1], states[:-1]):
        x_t, next_state = block_step(block, x_t, state)
        next_states.append(next_state)
    last = model.blocks[-1]
    time_output, next_state = time_mix_step(
        last.tm, last.ln1(x_t), states[-1]
    )
    x_t = x_t + last.drop(time_output)
    residual = last.drop(last.cm(last.ln2(x_t)))
    feature_rows = []
    for delay in DELAYS:
        if len(frame_history) >= delay:
            previous = frame_history[-delay]
            centered = (1.0 - torch.abs(current - previous)) * 2.0 - 1.0
        else:
            centered = torch.zeros_like(current)
        feature_rows.append(centered)
    feature = torch.cat(feature_rows, dim=-1)
    scale = gate(feature).unsqueeze(-1)
    x_t = x_t + (1.0 + scale) * residual
    next_states.append(next_state)
    next_history = (frame_history + [current])[-max(DELAYS) :]
    return model.head(x_t), next_states, next_history


@torch.inference_mode()
def generate_with_gate(
    model: nn.Module,
    gate: LastMLPLinkGate,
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
    frame_history: list[torch.Tensor] = []
    logits = None
    prompt_ids = [char_to_id.get(character, 0) for character in prompt]
    if not prompt_ids:
        prompt_ids = [char_to_id.get(" ", 0)]
    for token_id in prompt_ids:
        token = torch.tensor([[token_id]], device=device)
        logits, states, frame_history = step_with_gate(
            model, gate, token, states, frame_history
        )
    generated = []
    for _ in range(max_new):
        selected = choose_token(logits[0], temperature, top_k)
        generated.append(id_to_char.get(selected, "<UNK>"))
        token = torch.tensor([[selected]], device=device)
        logits, states, frame_history = step_with_gate(
            model, gate, token, states, frame_history
        )
    return "".join(generated)


def generation_audit(
    model: nn.Module,
    gate: LastMLPLinkGate,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
) -> dict[str, Any]:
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
    model.requires_grad_(False).eval()
    verification = verify_full_step(model, len(id_to_char), device)
    train_ids, val_ids, corpus_audit = p.load_local_corpus(
        corpus, char_to_id, 5701
    )
    train_windows = p.fixed_windows(train_ids, TRAIN_WINDOWS, 5702)
    val_windows = p.fixed_windows(val_ids, VAL_WINDOWS, 5703)
    train_cache = cache_windows(model, train_windows, device)
    val_cache = cache_windows(model, val_windows, device)
    train_queries = query_components(
        model,
        q.build_query_rows("train", q.a.d.TRAIN_FAMILIES),
        char_to_id,
        device,
    )
    sealed_queries = query_components(
        model,
        q.build_query_rows("sealed", q.a.d.SEALED_FAMILIES),
        char_to_id,
        device,
    )
    zero_state = LastMLPLinkGate().state_dict()
    zero_gate = load_gate(zero_state, device)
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
            model, train_cache, seed, "history_deranged", device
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
            "history_deranged",
            device,
        )
        zero_role = role_probe(
            zero_gate,
            "aligned",
            train_queries,
            sealed_queries,
            seed,
            device,
        )
        aligned_role = role_probe(
            aligned_gate,
            "aligned",
            train_queries,
            sealed_queries,
            seed,
            device,
        )
        deranged_role = role_probe(
            deranged_gate,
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
        model, zero_gate, char_to_id, id_to_char, device
    )
    candidate_generation = generation_audit(
        model, primary_gate, char_to_id, id_to_char, device
    )
    probe_ids = torch.arange(
        96, device=device, dtype=torch.long
    ).view(1, -1) % len(id_to_char)
    with torch.inference_mode():
        frames = model.glim_emb.struct_table[probe_ids]
        x = model.glim_emb.net(frames)
        for block in model.blocks[:-1]:
            x = block(x)
        last = model.blocks[-1]
        x = x + last.drop(last.tm(last.ln1(x)))
        residual = last.drop(last.cm(last.ln2(x)))
        zero_hidden = x + residual
        zero_link = link_features(frames, "aligned")
        gated_hidden = zero_hidden + zero_gate(zero_link).unsqueeze(-1) * residual
        zero_start_max_abs = float(
            (model.head(gated_hidden) - model(probe_ids)).abs().max().cpu()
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
    gates = {
        "checkpoint_sha_exact": metadata["checkpoint_sha256"]
        == EXPECTED_CHECKPOINT_SHA256,
        "selected_windows_unknown_zero": (
            int((train_windows == 0).sum()) == 0
            and int((val_windows == 0).sum()) == 0
        ),
        "zero_start_logits_exact": zero_start_max_abs == 0.0,
        "parameter_count_exact_175": sum(
            parameter.numel() for parameter in primary_gate.parameters()
        )
        == 175,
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
            "짧은 구조연결을 기존 마지막 MLP 잔차의 열림문으로만 "
            "사용하면 BPC 손상 없이 역할읽기와 생성이 좋아지는가"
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
            "new_parameters": 175,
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
        },
        "generation": {
            "baseline": baseline_generation,
            "candidate": candidate_generation,
        },
        "gates": gates,
        "numeric_verdict": (
            "GLIM57A_NUMERIC_PASS"
            if numeric_passed
            else "GLIM57A_NUMERIC_FAIL"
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
            "delays": DELAYS,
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
    parser.add_argument("--corpus", default="glim_j_train.jsonl")
    parser.add_argument(
        "--output", default="glim_57a_last_mlp_link_gate_results.json"
    )
    parser.add_argument(
        "--sidecar", default="glim_57a_last_mlp_link_gate_sidecar.pt"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
