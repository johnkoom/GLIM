#!/usr/bin/env python3
"""GLIM56A: 174-parameter three-beat GLIM-frame link mixing.

The active GLIM50 language body is frozen.  Only three by 58 zero-start mixing
values are learned.  They add centered XNOR agreement between the current
reversible GLIM frame and the previous 1/2/3 frames before the existing input
projection.  A history-deranged control preserves the operator and statistics
while breaking local order.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_50_COLAB as glim50
import GLIM_52A_PAIRED_ROLE_CONTRASTIVE_BINDING_LOCAL as q
from GLIM_50_GENERATE_LOCAL import (
    block_step,
    choose_token,
    load_checkpoint,
    seed_everything,
    verify_full_step,
)


EXPERIMENT_NAME = "GLIM56A_FRAME_THREE_BEAT_LINK_MIX"
EXPECTED_CHECKPOINT_SHA256 = (
    "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3"
)
SEEDS = (571, 572, 573)
DELAYS = (1, 2, 3)
SEQ_LEN = 128
TRAIN_WINDOWS = 384
VAL_WINDOWS = 128
TRAIN_STEPS = 180
BATCH_SIZE = 4
LEARNING_RATE = 2.0e-2
ROLE_STEPS = 400
ROLE_LR = 1.0e-3
GENERATION_LENGTH = 128
GENERATION_PROMPTS = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "옛날 어느 작은 마을에",
)


class FrameLinkMixer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.alpha = nn.Parameter(
            torch.zeros(len(DELAYS), glim50.STRUCT_DIM)
        )

    def effective_alpha(self) -> torch.Tensor:
        return torch.tanh(self.alpha)

    def forward(self, frames: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "zero":
            return frames
        if mode not in {"aligned", "history_deranged"}:
            raise ValueError(mode)
        mixed = frames
        weights = self.effective_alpha().to(frames.dtype)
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
            agreement = 1.0 - torch.abs(frames - previous)
            centered = agreement * 2.0 - 1.0
            valid = torch.ones(
                batch, length, 1, device=frames.device, dtype=frames.dtype
            )
            valid[:, :delay] = 0.0
            mixed = mixed + centered * weights[row].view(1, 1, -1) * valid
        return mixed


def link_hidden(
    model: nn.Module,
    mixer: FrameLinkMixer,
    char_ids: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    frames = model.glim_emb.struct_table[char_ids]
    enhanced = mixer(frames, mode)
    hidden = model.glim_emb.net(enhanced)
    for block in model.blocks:
        hidden = block(hidden)
    return hidden


def link_forward(
    model: nn.Module,
    mixer: FrameLinkMixer,
    char_ids: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    return model.head(link_hidden(model, mixer, char_ids, mode))


def load_local_corpus(
    path: Path,
    char_to_id: dict[str, int],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    documents = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            essay = row.get("essay")
            if isinstance(essay, str) and len(essay) > SEQ_LEN + 8:
                documents.append(essay.strip())
    if len(documents) < 20:
        raise RuntimeError("local corpus has too few documents")
    generator = np.random.default_rng(seed)
    order = generator.permutation(len(documents))
    split = int(len(order) * 0.85)
    train_documents = [documents[index] for index in order[:split]]
    val_documents = [documents[index] for index in order[split:]]
    train_text = "\n".join(train_documents)
    val_text = "\n".join(val_documents)
    unknown = sorted(
        {
            character
            for text in (train_text, val_text)
            for character in text
            if character not in char_to_id
        }
    )
    train_ids = np.asarray(
        [char_to_id.get(character, 0) for character in train_text],
        dtype=np.int64,
    )
    val_ids = np.asarray(
        [char_to_id.get(character, 0) for character in val_text],
        dtype=np.int64,
    )
    return train_ids, val_ids, {
        "documents": len(documents),
        "train_documents": len(train_documents),
        "val_documents": len(val_documents),
        "train_characters": len(train_ids),
        "val_characters": len(val_ids),
        "unknown_characters": unknown,
        "unknown_rate": float(
            (np.count_nonzero(train_ids == 0) + np.count_nonzero(val_ids == 0))
            / (len(train_ids) + len(val_ids))
        ),
    }


def fixed_windows(
    ids: np.ndarray, count: int, seed: int
) -> torch.Tensor:
    available = len(ids) - SEQ_LEN - 1
    if available <= 0:
        raise RuntimeError("corpus split is shorter than sequence")
    bad = (ids == 0).astype(np.int64)
    prefix = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(bad)))
    starts_all = np.arange(available, dtype=np.int64)
    bad_counts = (
        prefix[starts_all + SEQ_LEN + 1] - prefix[starts_all]
    )
    valid_starts = starts_all[bad_counts == 0]
    if len(valid_starts) < count:
        raise RuntimeError(
            f"too few zero-OOV windows: {len(valid_starts)} < {count}"
        )
    generator = np.random.default_rng(seed)
    starts = generator.choice(
        valid_starts, size=count, replace=False
    )
    rows = np.stack(
        [ids[start : start + SEQ_LEN + 1] for start in starts]
    )
    return torch.from_numpy(rows).long()


def autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


@torch.inference_mode()
def evaluate_bpc(
    model: nn.Module,
    mixer: FrameLinkMixer,
    windows: torch.Tensor,
    mode: str,
    device: torch.device,
) -> dict[str, float]:
    losses = []
    for begin in range(0, len(windows), BATCH_SIZE):
        rows = windows[begin : begin + BATCH_SIZE].to(device)
        logits = link_forward(model, mixer, rows[:, :-1], mode)
        loss = F.cross_entropy(
            logits.float().transpose(1, 2), rows[:, 1:], reduction="none"
        )
        losses.append(loss.cpu())
    values = torch.cat(losses)
    ce = float(values.mean())
    return {
        "ce": ce,
        "bpc": ce / math.log(2.0),
        "ppl": math.exp(min(ce, 20.0)),
    }


def train_mixer(
    model: nn.Module,
    train_windows: torch.Tensor,
    seed: int,
    mode: str,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    seed_everything(seed)
    mixer = FrameLinkMixer().to(device)
    optimizer = torch.optim.AdamW(
        mixer.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )
    generator = np.random.default_rng(seed + 18001)
    schedule = generator.integers(
        0,
        len(train_windows),
        size=(TRAIN_STEPS, BATCH_SIZE),
        dtype=np.int32,
    )
    history = []
    for step, raw_indices in enumerate(schedule, start=1):
        rows = train_windows[
            torch.from_numpy(raw_indices).long()
        ].to(device)
        optimizer.zero_grad(set_to_none=True)
        # Keep the frozen RWKV recurrence in float32 while differentiating
        # through its exponential scan. Windows/steps/gates stay unchanged;
        # fp16 backward can overflow before the first experimental result.
        logits = link_forward(model, mixer, rows[:, :-1], mode)
        loss = F.cross_entropy(
            logits.float().transpose(1, 2), rows[:, 1:]
        )
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(mixer.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite frame-link gradient")
        optimizer.step()
        if step in {1, 30, 60, 120, TRAIN_STEPS}:
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "gradient": float(gradient.detach().cpu()),
                    "effective_abs_mean": float(
                        mixer.effective_alpha().abs().mean().detach().cpu()
                    ),
                    "effective_abs_max": float(
                        mixer.effective_alpha().abs().max().detach().cpu()
                    ),
                }
            )
    state = {
        name: value.detach().cpu().clone()
        for name, value in mixer.state_dict().items()
    }
    del mixer, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state, {
        "mode": mode,
        "steps": TRAIN_STEPS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "history": history,
    }


def load_mixer(
    state: dict[str, torch.Tensor], device: torch.device
) -> FrameLinkMixer:
    mixer = FrameLinkMixer().to(device)
    mixer.load_state_dict(state, strict=True)
    mixer.eval()
    return mixer


@torch.inference_mode()
def encode_query_rows(
    model: nn.Module,
    mixer: FrameLinkMixer,
    rows: Sequence[q.QueryRow],
    char_to_id: dict[str, int],
    mode: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    features = []
    labels = []
    for row in rows:
        ids = torch.tensor(
            [[char_to_id.get(character, 0) for character in row.query]],
            dtype=torch.long,
            device=device,
        )
        hidden = link_hidden(model, mixer, ids, mode)
        features.append(hidden[0, -1].float().cpu())
        labels.append(row.role)
    return torch.stack(features), torch.tensor(labels, dtype=torch.float32)


def role_probe(
    model: nn.Module,
    mixer: FrameLinkMixer,
    mode: str,
    char_to_id: dict[str, int],
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    train_rows = q.build_query_rows("train", q.a.d.TRAIN_FAMILIES)
    sealed_rows = q.build_query_rows("sealed", q.a.d.SEALED_FAMILIES)
    train_x, train_y = encode_query_rows(
        model, mixer, train_rows, char_to_id, mode, device
    )
    sealed_x, sealed_y = encode_query_rows(
        model, mixer, sealed_rows, char_to_id, mode, device
    )
    seed_everything(seed + 18101)
    head = nn.Linear(train_x.shape[-1], 1).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=ROLE_LR, weight_decay=1.0e-4
    )
    x = train_x.to(device)
    y = train_y.to(device)
    for _ in range(ROLE_STEPS):
        optimizer.zero_grad(set_to_none=True)
        logits = head(x).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        train_predictions = (
            head(x).squeeze(-1) >= 0
        ).float().cpu()
        sealed_logits = head(sealed_x.to(device)).squeeze(-1).float().cpu()
    sealed_predictions = (sealed_logits >= 0).float()
    result = {
        "train_accuracy": float((train_predictions == train_y).float().mean()),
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
    del head, optimizer, x
    return result


@torch.inference_mode()
def step_with_link(
    model: nn.Module,
    mixer: FrameLinkMixer,
    token_ids: torch.Tensor,
    states,
    frame_history: list[torch.Tensor],
) -> tuple[torch.Tensor, list[Any], list[torch.Tensor]]:
    current = model.glim_emb.struct_table[token_ids].squeeze(1)
    enhanced = current
    weights = mixer.effective_alpha().to(current.dtype)
    for row, delay in enumerate(DELAYS):
        if len(frame_history) >= delay:
            previous = frame_history[-delay]
            centered = (1.0 - torch.abs(current - previous)) * 2.0 - 1.0
            enhanced = enhanced + centered * weights[row].view(1, -1)
    x_t = model.glim_emb.net(enhanced.unsqueeze(1)).squeeze(1)
    if states is None:
        states = [None] * len(model.blocks)
    next_states = []
    for block, state in zip(model.blocks, states):
        x_t, next_state = block_step(block, x_t, state)
        next_states.append(next_state)
    next_history = (frame_history + [current])[-max(DELAYS) :]
    return model.head(x_t), next_states, next_history


@torch.inference_mode()
def generate_with_link(
    model: nn.Module,
    mixer: FrameLinkMixer,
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
    with autocast(device):
        for token_id in prompt_ids:
            token = torch.tensor([[token_id]], device=device)
            logits, states, frame_history = step_with_link(
                model, mixer, token, states, frame_history
            )
    generated = []
    for _ in range(max_new):
        selected = choose_token(logits[0], temperature, top_k)
        generated.append(id_to_char.get(selected, "<UNK>"))
        token = torch.tensor([[selected]], device=device)
        with autocast(device):
            logits, states, frame_history = step_with_link(
                model, mixer, token, states, frame_history
            )
    return "".join(generated)


def text_metrics(text: str) -> dict[str, float]:
    trigrams = [text[index : index + 3] for index in range(max(0, len(text) - 2))]
    repeat = (
        0.0 if not trigrams else 1.0 - len(set(trigrams)) / len(trigrams)
    )
    return {
        "trigram_repeat_rate": float(repeat),
        "unique_character_ratio": float(len(set(text)) / max(1, len(text))),
    }


def generation_audit(
    model: nn.Module,
    mixer: FrameLinkMixer,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
) -> dict[str, Any]:
    records = []
    for generation_mode, temperature, top_k, seed_base in (
        ("greedy", 0.0, 0, 19000),
        ("sample", 0.8, 40, 19500),
    ):
        for index, prompt in enumerate(GENERATION_PROMPTS):
            continuation = generate_with_link(
                model,
                mixer,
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
                    **text_metrics(continuation),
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
    train_ids, val_ids, corpus_audit = load_local_corpus(
        corpus, char_to_id, 5701
    )
    train_windows = fixed_windows(train_ids, TRAIN_WINDOWS, 5702)
    val_windows = fixed_windows(val_ids, VAL_WINDOWS, 5703)
    zero_state = FrameLinkMixer().state_dict()
    zero_mixer = load_mixer(zero_state, device)
    probe_ids = torch.arange(
        96, device=device, dtype=torch.long
    ).view(1, -1) % len(id_to_char)
    with torch.inference_mode():
        zero_reference = model(probe_ids).float()
        zero_candidate = link_forward(
            model, zero_mixer, probe_ids, "zero"
        ).float()
    zero_start_max_abs = float(
        (zero_candidate - zero_reference).abs().max().cpu()
    )
    zero_bpc = evaluate_bpc(
        model, zero_mixer, val_windows, "zero", device
    )
    zero_role_by_seed = {}
    seed_rows = []
    primary_state = None
    for seed in SEEDS:
        aligned_state, aligned_training = train_mixer(
            model, train_windows, seed, "aligned", device
        )
        deranged_state, deranged_training = train_mixer(
            model, train_windows, seed, "history_deranged", device
        )
        aligned_mixer = load_mixer(aligned_state, device)
        deranged_mixer = load_mixer(deranged_state, device)
        aligned_bpc = evaluate_bpc(
            model, aligned_mixer, val_windows, "aligned", device
        )
        deranged_bpc = evaluate_bpc(
            model,
            deranged_mixer,
            val_windows,
            "history_deranged",
            device,
        )
        zero_role = role_probe(
            model, zero_mixer, "zero", char_to_id, seed, device
        )
        aligned_role = role_probe(
            model, aligned_mixer, "aligned", char_to_id, seed, device
        )
        deranged_role = role_probe(
            model,
            deranged_mixer,
            "history_deranged",
            char_to_id,
            seed,
            device,
        )
        zero_role_by_seed[str(seed)] = zero_role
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
                "aligned_minus_deranged_gain": (
                    aligned_gain - deranged_gain
                ),
                "aligned_role_gain": (
                    aligned_role["sealed_accuracy"]
                    - zero_role["sealed_accuracy"]
                ),
            }
        )
        if seed == SEEDS[0]:
            primary_state = aligned_state
        del aligned_mixer, deranged_mixer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if primary_state is None:
        raise AssertionError("primary state missing")
    primary_mixer = load_mixer(primary_state, device)
    baseline_generation = generation_audit(
        model, zero_mixer, char_to_id, id_to_char, device
    )
    candidate_generation = generation_audit(
        model, primary_mixer, char_to_id, id_to_char, device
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
        "parameter_count_exact_174": sum(
            parameter.numel() for parameter in primary_mixer.parameters()
        )
        == 174,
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
            "현재 GLIM 구조틀과 직전 1·2·3글자 구조틀의 일치 흔적을 "
            "174개 입력혼합값으로 누적하면 자연문 BPC와 역할읽기 및 "
            "실제 생성품질이 함께 좋아지는가"
        ),
        "claim_boundary": (
            "로컬 고정 자연문과 제한된 역할질의 판이다. 2G 전체 "
            "성능이나 장거리 의미 개선을 증명하지 않는다."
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
            "delays": list(DELAYS),
            "new_parameters": 174,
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
            "GLIM56A_NUMERIC_PASS"
            if numeric_passed
            else "GLIM56A_NUMERIC_FAIL"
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
            "mixer_state_dict": primary_state,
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
        "--output", default="glim_56a_frame_three_beat_link_results.json"
    )
    parser.add_argument(
        "--sidecar", default="glim_56a_frame_three_beat_link_sidecar.pt"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
