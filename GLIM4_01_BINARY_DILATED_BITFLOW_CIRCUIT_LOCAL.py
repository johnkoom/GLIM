#!/usr/bin/env python3
"""Train a binary causal bitflow circuit directly on executable GLIM bits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_RAW_CONTEXT_TREE_MIXER_LOCAL as raw
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DESIGN = ROOT / "GLIM4_01_BINARY_DILATED_BITFLOW_CIRCUIT_사전설계.md"
TABLE_BITS = 23
TRAIN_CHARS = 1_000_000
CALIBRATION_SLICE = (512_500, 525_000)
TEST_SLICE = (525_000, 575_000)
CHANNELS = 64
BLOCKS = 11
FULL_DILATIONS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
LOCAL_DILATIONS = (1, 2, 4, 8, 16, 32, 64, 1, 2, 4, 8)
EVAL_CONTEXT = sum(FULL_DILATIONS)
SCORE_BITS = 1_024
BATCH_SIZE = 16
TRAIN_STEPS = 1_200
LEARNING_RATE = 2e-3
WARMUP_STEPS = 100
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
RESIDUAL_WEIGHTS = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
SEED = 40_104_001


@njit
def encode_with_base_probability(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    keys: np.ndarray,
    used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    stats: np.ndarray,
) -> tuple:
    total_bits = 0
    for token in ids:
        total_bits += int(lengths[int(token)])
    bits = np.empty(total_bits, dtype=np.uint8)
    base_probability = np.empty(total_bits, dtype=np.float32)
    character_starts = np.empty(len(ids) + 1, dtype=np.int64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    character_starts[0] = 0
    for character, raw_token in enumerate(ids):
        token = int(raw_token)
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            base_probability[cursor] = raw.base_probability_one(
                rolling, bits_seen, keys, used, long_zero, long_one,
                short_zero, short_one, stats,
            )
            bits[cursor] = np.uint8(bit)
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
            cursor += 1
        character_starts[character + 1] = cursor
    return bits, base_probability, character_starts


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def hard_sign(value: torch.Tensor) -> torch.Tensor:
    hard = torch.where(value >= 0.0, torch.ones_like(value), -torch.ones_like(value))
    return value + (hard - value).detach()


class BinaryCausalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, rotation: int) -> None:
        super().__init__()
        self.channels = channels
        self.dilation = dilation
        self.rotation = rotation
        self.depthwise = nn.Parameter(torch.empty(channels, 1, 2))
        self.pointwise = nn.Parameter(torch.empty(channels, channels, 1))
        self.norm = nn.LayerNorm(channels)
        nn.init.uniform_(self.depthwise, -0.2, 0.2)
        nn.init.uniform_(self.pointwise, -0.1, 0.1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        depthwise = hard_sign(self.depthwise) / math.sqrt(2.0)
        delayed = F.conv1d(
            F.pad(hidden, (self.dilation, 0)),
            depthwise,
            dilation=self.dilation,
            groups=self.channels,
        )
        pointwise = hard_sign(self.pointwise) / math.sqrt(float(self.channels))
        mixed = F.conv1d(delayed, pointwise)
        mixed = self.norm(mixed.transpose(1, 2)).transpose(1, 2)
        result = hard_sign(hidden + 0.5 * mixed)
        return torch.roll(result, shifts=self.rotation, dims=1)


class BinaryDilatedBitflow(nn.Module):
    def __init__(self, dilations: tuple[int, ...]) -> None:
        super().__init__()
        self.dilations = dilations
        self.input_polarity = nn.Parameter(torch.empty(CHANNELS))
        self.input_bias = nn.Parameter(torch.zeros(CHANNELS))
        self.blocks = nn.ModuleList([
            BinaryCausalBlock(CHANNELS, dilation, (index * 7 + 1) % CHANNELS)
            for index, dilation in enumerate(dilations)
        ])
        self.output_weight = nn.Parameter(torch.empty(1, CHANNELS, 1))
        self.output_bias = nn.Parameter(torch.zeros(1))
        nn.init.uniform_(self.input_polarity, -1.0, 1.0)
        nn.init.uniform_(self.output_weight, -0.1, 0.1)

    def forward(self, bits: torch.Tensor) -> torch.Tensor:
        bipolar = bits.mul(2.0).sub(1.0).unsqueeze(1)
        polarity = hard_sign(self.input_polarity).view(1, CHANNELS, 1)
        hidden = hard_sign(bipolar * polarity + self.input_bias.view(1, CHANNELS, 1))
        for block in self.blocks:
            hidden = block(hidden)
        weight = hard_sign(self.output_weight) / math.sqrt(float(CHANNELS))
        residual = F.conv1d(hidden, weight, self.output_bias).squeeze(1)
        return 4.0 * torch.tanh(residual / 4.0)


def parameter_audit(model: nn.Module) -> dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    binary = (
        model.input_polarity.numel() + model.output_weight.numel()
        + sum(block.depthwise.numel() + block.pointwise.numel() for block in model.blocks)
    )
    threshold = total - binary
    return {
        "total_train_parameters": int(total),
        "binary_forward_parameters": int(binary),
        "threshold_parameters": int(threshold),
        "packed_binary_parameter_bytes": int(math.ceil(binary / 8)),
    }


def clamp_latents(model: nn.Module) -> None:
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if any(piece in name for piece in ("depthwise", "pointwise", "polarity", "output_weight")):
                parameter.clamp_(-1.0, 1.0)


def learning_rate(step: int, total_steps: int) -> float:
    if step < WARMUP_STEPS:
        return LEARNING_RATE * max((step + 1) / WARMUP_STEPS, 1e-3)
    progress = (step - WARMUP_STEPS) / max(total_steps - WARMUP_STEPS, 1)
    return LEARNING_RATE * 0.5 * (1.0 + math.cos(math.pi * progress))


def make_batch(
    bits: np.ndarray,
    base_logit: np.ndarray,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    window = EVAL_CONTEXT + SCORE_BITS
    starts = rng.integers(0, len(bits) - window - 1, size=BATCH_SIZE)
    x = np.stack([bits[start:start + window] for start in starts])
    y = np.stack([bits[start + 1:start + window + 1] for start in starts])
    base = np.stack([base_logit[start + 1:start + window + 1] for start in starts])
    start = EVAL_CONTEXT - 1
    stop = start + SCORE_BITS
    return (
        torch.from_numpy(x).to(device=device, dtype=torch.float32),
        torch.from_numpy(y[:, start:stop]).to(device=device, dtype=torch.float32),
        torch.from_numpy(base[:, start:stop]).to(device=device, dtype=torch.float32),
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    bits: np.ndarray,
    base_logit: np.ndarray,
    characters: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    window = EVAL_CONTEXT + SCORE_BITS
    maximum_start = len(bits) - window - 1
    starts = np.arange(0, maximum_start + 1, SCORE_BITS, dtype=np.int64)
    losses = np.zeros(len(RESIDUAL_WEIGHTS), dtype=np.float64)
    scored_bits = 0
    batch = 8
    for cursor in range(0, len(starts), batch):
        selected = starts[cursor:cursor + batch]
        x = np.stack([bits[start:start + window] for start in selected])
        y = np.stack([
            bits[start + EVAL_CONTEXT:start + EVAL_CONTEXT + SCORE_BITS]
            for start in selected
        ])
        base = np.stack([
            base_logit[start + EVAL_CONTEXT:start + EVAL_CONTEXT + SCORE_BITS]
            for start in selected
        ])
        tensor_x = torch.from_numpy(x).to(device=device, dtype=torch.float32)
        residual = model(tensor_x)[:, EVAL_CONTEXT - 1:EVAL_CONTEXT - 1 + SCORE_BITS]
        tensor_y = torch.from_numpy(y).to(device=device, dtype=torch.float32)
        tensor_base = torch.from_numpy(base).to(device=device, dtype=torch.float32)
        for index, weight in enumerate(RESIDUAL_WEIGHTS):
            logits = tensor_base + float(weight) * residual
            losses[index] += float(
                F.binary_cross_entropy_with_logits(logits, tensor_y, reduction="sum").item()
                / math.log(2.0)
            )
        scored_bits += int(tensor_y.numel())
    effective_characters = characters * scored_bits / max(len(bits), 1)
    return {
        "bpc_by_residual_weight": {
            str(float(weight)): float(losses[index] / effective_characters)
            for index, weight in enumerate(RESIDUAL_WEIGHTS)
        },
        "scored_bits": scored_bits,
        "effective_characters": float(effective_characters),
        "finite": bool(np.isfinite(losses).all()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("full", "local"), required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() or args.checkpoint.exists():
        raise FileExistsError(args.output if args.output.exists() else args.checkpoint)
    started = time.perf_counter()
    seed_all(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    with np.load(CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_val = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    train = all_train[:TRAIN_CHARS]
    calibration = all_val[CALIBRATION_SLICE[0]:CALIBRATION_SLICE[1]]
    test = all_val[TEST_SLICE[0]:TEST_SLICE[1]]
    codes, lengths, code_audit = g713.true_codewords(chars)
    tables = g713.train_tables_variable(train, codes, lengths, TABLE_BITS)
    *base_arrays, base_stats = tables
    train_bits, train_base_p, _ = encode_with_base_probability(
        train, codes, lengths, *base_arrays, base_stats,
    )
    cal_bits, cal_base_p, _ = encode_with_base_probability(
        calibration, codes, lengths, *base_arrays, base_stats,
    )
    test_bits, test_base_p, _ = encode_with_base_probability(
        test, codes, lengths, *base_arrays, base_stats,
    )
    train_base_logit = np.log(np.clip(train_base_p, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - train_base_p, 1e-6, 1.0)).astype(np.float32)
    cal_base_logit = np.log(np.clip(cal_base_p, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - cal_base_p, 1e-6, 1.0)).astype(np.float32)
    test_base_logit = np.log(np.clip(test_base_p, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - test_base_p, 1e-6, 1.0)).astype(np.float32)
    dilations = FULL_DILATIONS if args.mode == "full" else LOCAL_DILATIONS
    model = BinaryDilatedBitflow(dilations).to(device)
    audit = parameter_audit(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(SEED)
    history: list[dict[str, float]] = []
    print(
        f"[BDBC-{args.mode}] device={torch.cuda.get_device_name(device)} "
        f"bits={len(train_bits):,} params={audit['total_train_parameters']:,} "
        f"receptive={sum(dilations) + 1}",
        flush=True,
    )
    model.train()
    for step in range(args.steps):
        lr = learning_rate(step, args.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, target, base = make_batch(train_bits, train_base_logit, rng, device)
        optimizer.zero_grad(set_to_none=True)
        residual = model(x)[:, EVAL_CONTEXT - 1:EVAL_CONTEXT - 1 + SCORE_BITS]
        loss = F.binary_cross_entropy_with_logits(base + residual, target)
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite loss at step {step + 1}")
        loss.backward()
        gradient = float(torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP).item())
        optimizer.step()
        clamp_latents(model)
        if (step + 1) % 200 == 0 or step == 0 or step + 1 == args.steps:
            row = {
                "step": float(step + 1),
                "loss_bits_per_bit": float(loss.item() / math.log(2.0)),
                "gradient_norm": gradient,
                "learning_rate": lr,
            }
            history.append(row)
            print(
                f"[BDBC-{args.mode}] {step + 1}/{args.steps} "
                f"bit_ce={row['loss_bits_per_bit']:.5f} grad={gradient:.4f}",
                flush=True,
            )
    calibration_eval = evaluate(
        model, cal_bits, cal_base_logit, len(calibration), device,
    )
    selected_weight = min(
        RESIDUAL_WEIGHTS,
        key=lambda weight: (
            calibration_eval["bpc_by_residual_weight"][str(float(weight))], weight,
        ),
    )
    test_eval = evaluate(model, test_bits, test_base_logit, len(test), device)
    base_bpc = test_eval["bpc_by_residual_weight"]["0.0"]
    final_bpc = test_eval["bpc_by_residual_weight"][str(float(selected_weight))]
    checkpoint = {
        "schema": "GLIM4_01_BINARY_DILATED_BITFLOW_CHECKPOINT_V1",
        "mode": args.mode,
        "dilations": dilations,
        "channels": CHANNELS,
        "state_dict": model.state_dict(),
        "code_sha256": provenance.sha256_file(Path(__file__)),
    }
    torch.save(checkpoint, args.checkpoint)
    result = {
        "schema": "GLIM4_01_BINARY_DILATED_BITFLOW_CIRCUIT_V1",
        "mode": args.mode,
        "verdict": "MEASURED_TRUE_INTERNAL_CONTROL",
        "device": {
            "cuda_index": args.device,
            "name": torch.cuda.get_device_name(device),
            "total_memory": int(torch.cuda.get_device_properties(device).total_memory),
        },
        "configuration": {
            "train_chars": len(train),
            "train_bits": len(train_bits),
            "calibration_slice": list(CALIBRATION_SLICE),
            "test_slice": list(TEST_SLICE),
            "channels": CHANNELS,
            "dilations": list(dilations),
            "receptive_field_bits": sum(dilations) + 1,
            "common_scoring_context_bits": EVAL_CONTEXT + 1,
            "score_bits_per_window": SCORE_BITS,
            "batch_size": BATCH_SIZE,
            "train_steps": args.steps,
            "scored_training_bits": args.steps * BATCH_SIZE * SCORE_BITS,
            "residual_weights": RESIDUAL_WEIGHTS.tolist(),
            "forward_activation": "exact bipolar hard sign",
            "forward_weight": "exact bipolar hard sign",
            "training_backward": "float32 straight-through estimator",
        },
        "parameters": audit,
        "selected_residual_weight": float(selected_weight),
        "base_bpc": float(base_bpc),
        "final_bpc": float(final_bpc),
        "gain_over_base_bpc": float(base_bpc - final_bpc),
        "calibration": calibration_eval,
        "test": test_eval,
        "history": history,
        "finite": bool(
            calibration_eval["finite"] and test_eval["finite"]
            and all(math.isfinite(value) for row in history for value in row.values())
        ),
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "cache_sha256": provenance.sha256_file(CACHE),
            "train_sha256": provenance.array_sha256(train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "checkpoint_path": str(args.checkpoint.resolve()),
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "code_audit": code_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "claim_boundary": "1M TRUE internal full/local circuit test; no GLIM control/scale/packed-speed/model victory claim",
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[BDBC-{args.mode}] base={base_bpc:.6f} final={final_bpc:.6f} "
        f"gain={base_bpc - final_bpc:+.6f} weight={float(selected_weight):.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
