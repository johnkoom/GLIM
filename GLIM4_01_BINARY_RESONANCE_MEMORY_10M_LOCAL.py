#!/usr/bin/env python3
"""Learned binary content-addressed resonance over the raw GLIM bit stream."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BINARY_DILATED_BITFLOW_CIRCUIT_LOCAL as core
import GLIM4_01_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT_AUDIT as canonical
import GLIM4_01_PHASE_PARSED_BINARY_BITFLOW_10M_LOCAL as phasecore
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = core.CACHE
PARENT_FULL = ROOT / "GLIM4_01_PHASE_PARSED_BINARY_BITFLOW_10M_FULL.json"
PARENT_LOCAL = ROOT / "GLIM4_01_PHASE_PARSED_BINARY_BITFLOW_10M_LOCAL_CONTROL.json"
DESIGN = ROOT / "GLIM4_01_BINARY_RESONANCE_MEMORY_10M_사전설계.md"
BASE_CHARS = 5_000_000
CIRCUIT_CHARS = 5_000_000
TABLE_BITS = 25
CALIBRATION_SLICE = (700_000, 712_500)
TEST_SLICE = (712_500, 762_500)
CHANNELS = 128
INPUT_BITS = 7
KEY_BITS = 32
LOCAL_DILATIONS = (1, 2, 4, 8, 16, 32)
MEMORY_BITS = 512
MINIMUM_DISTANCE = 64
TOP_K = 4
SCORE_BITS = 256
BATCH_SIZE = 16
WINDOW_BITS = MEMORY_BITS + SCORE_BITS
QUERY_START = MEMORY_BITS - 1
TRAIN_STEPS = 5_000
LEARNING_RATE = 1e-3
WARMUP_STEPS = 500
SEED = core.SEED


class BinaryResonanceMemory(nn.Module):
    def __init__(self, enabled: bool) -> None:
        super().__init__()
        self.enabled = enabled
        self.input_weight = nn.Parameter(torch.empty(CHANNELS, INPUT_BITS, 1))
        self.input_bias = nn.Parameter(torch.zeros(CHANNELS))
        self.blocks = nn.ModuleList([
            core.BinaryCausalBlock(CHANNELS, dilation, (index * 7 + 1) % CHANNELS)
            for index, dilation in enumerate(LOCAL_DILATIONS)
        ])
        self.local_weight = nn.Parameter(torch.empty(1, CHANNELS, 1))
        self.local_bias = nn.Parameter(torch.zeros(1))
        self.query_weight = nn.Parameter(torch.empty(KEY_BITS, CHANNELS, 1))
        self.key_weight = nn.Parameter(torch.empty(KEY_BITS, CHANNELS, 1))
        self.cache_gain = nn.Parameter(torch.tensor(0.25))
        nn.init.uniform_(self.input_weight, -0.2, 0.2)
        nn.init.uniform_(self.local_weight, -0.1, 0.1)
        nn.init.uniform_(self.query_weight, -0.1, 0.1)
        nn.init.uniform_(self.key_weight, -0.1, 0.1)

    def encode(self, bits: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
        bit_plane = bits.unsqueeze(1)
        shifts = torch.arange(6, device=phases.device).view(1, 6, 1)
        phase_planes = ((phases.to(torch.int64).unsqueeze(1) >> shifts) & 1).to(bits.dtype)
        inputs = torch.cat((bit_plane, phase_planes), dim=1).mul(2.0).sub(1.0)
        weight = core.hard_sign(self.input_weight) / math.sqrt(float(INPUT_BITS))
        hidden = core.hard_sign(F.conv1d(inputs, weight, self.input_bias))
        for block in self.blocks:
            hidden = block(hidden)
        return hidden

    def forward(self, bits: torch.Tensor, phases: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        hidden = self.encode(bits, phases)
        query_hidden = hidden[:, :, QUERY_START:QUERY_START + SCORE_BITS]
        local_weight = core.hard_sign(self.local_weight) / math.sqrt(float(CHANNELS))
        local = F.conv1d(query_hidden, local_weight, self.local_bias).squeeze(1)
        audit = {
            "mean_valid_candidates": torch.zeros((), device=bits.device),
            "mean_top_similarity": torch.zeros((), device=bits.device),
            "mean_absolute_vote": torch.zeros((), device=bits.device),
        }
        if not self.enabled:
            return 4.0 * torch.tanh(local / 4.0), audit
        query_weight = core.hard_sign(self.query_weight) / math.sqrt(float(CHANNELS))
        key_weight = core.hard_sign(self.key_weight) / math.sqrt(float(CHANNELS))
        queries = core.hard_sign(F.conv1d(query_hidden, query_weight))
        keys = core.hard_sign(F.conv1d(hidden, key_weight))
        scores = torch.einsum("bdq,bdk->bqk", queries, keys) / math.sqrt(float(KEY_BITS))
        query_positions = torch.arange(
            QUERY_START, QUERY_START + SCORE_BITS, device=bits.device,
        ).view(1, SCORE_BITS, 1)
        key_positions = torch.arange(WINDOW_BITS, device=bits.device).view(1, 1, WINDOW_BITS)
        distance = query_positions - key_positions
        decision_phases = phases[:, 1:]
        decision_phases = torch.cat((decision_phases, decision_phases[:, -1:]), dim=1)
        query_phase = decision_phases[:, QUERY_START:QUERY_START + SCORE_BITS].unsqueeze(2)
        key_phase = decision_phases.unsqueeze(1)
        valid = (
            (distance >= MINIMUM_DISTANCE)
            & (distance <= MEMORY_BITS)
            & (query_phase == key_phase)
        )
        masked_scores = scores.masked_fill(~valid, -1.0e4)
        soft = torch.softmax(masked_scores, dim=-1)
        top_values, top_indices = torch.topk(masked_scores, TOP_K, dim=-1)
        top_valid = top_values > -1.0e3
        hard = torch.zeros_like(scores)
        hard.scatter_(2, top_indices, top_valid.to(scores.dtype))
        hard = hard / hard.sum(dim=-1, keepdim=True).clamp_min(1.0)
        any_valid = valid.any(dim=-1, keepdim=True).to(scores.dtype)
        weights = (soft + (hard - soft).detach()) * any_valid
        successor = torch.cat((bits[:, 1:], bits[:, -1:]), dim=1).mul(2.0).sub(1.0)
        vote = torch.einsum("bqk,bk->bq", weights, successor)
        residual = local + self.cache_gain * vote
        audit = {
            "mean_valid_candidates": valid.sum(dim=-1).float().mean(),
            "mean_top_similarity": torch.where(
                any_valid.squeeze(-1) > 0,
                top_values[:, :, 0] / math.sqrt(float(KEY_BITS)),
                torch.zeros_like(top_values[:, :, 0]),
            ).mean(),
            "mean_absolute_vote": vote.abs().mean(),
        }
        return 4.0 * torch.tanh(residual / 4.0), audit


def parameter_audit(model: BinaryResonanceMemory) -> dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    binary = (
        model.input_weight.numel() + model.local_weight.numel()
        + model.query_weight.numel() + model.key_weight.numel()
        + sum(block.depthwise.numel() + block.pointwise.numel() for block in model.blocks)
    )
    return {
        "total_train_parameters": int(total),
        "binary_forward_parameters": int(binary),
        "threshold_and_gain_parameters": int(total - binary),
        "packed_binary_parameter_bytes": int(math.ceil(binary / 8)),
        "runtime_key_bits": KEY_BITS,
        "runtime_memory_key_bytes": int(MEMORY_BITS * KEY_BITS / 8),
    }


def clamp_latents(model: nn.Module) -> None:
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if any(piece in name for piece in (
                "depthwise", "pointwise", "input_weight", "local_weight",
                "query_weight", "key_weight",
            )):
                parameter.clamp_(-1.0, 1.0)
        if hasattr(model, "cache_gain"):
            model.cache_gain.clamp_(0.0, 8.0)


def make_batch(bits, phases, base_logit, rng, device):
    starts = rng.integers(0, len(bits) - WINDOW_BITS - 1, size=BATCH_SIZE)
    x = np.stack([bits[start:start + WINDOW_BITS] for start in starts])
    p = np.stack([phases[start:start + WINDOW_BITS] for start in starts])
    y = np.stack([
        bits[start + MEMORY_BITS:start + MEMORY_BITS + SCORE_BITS]
        for start in starts
    ])
    base = np.stack([
        base_logit[start + MEMORY_BITS:start + MEMORY_BITS + SCORE_BITS]
        for start in starts
    ])
    return (
        torch.from_numpy(x).to(device=device, dtype=torch.float32),
        torch.from_numpy(p).to(device=device, dtype=torch.uint8),
        torch.from_numpy(y).to(device=device, dtype=torch.float32),
        torch.from_numpy(base).to(device=device, dtype=torch.float32),
    )


@torch.no_grad()
def evaluate(model, bits, phases, base_logit, characters, device):
    model.eval()
    maximum_start = len(bits) - WINDOW_BITS - 1
    starts = np.arange(0, maximum_start + 1, SCORE_BITS, dtype=np.int64)
    losses = np.zeros(len(core.RESIDUAL_WEIGHTS), dtype=np.float64)
    scored_bits = 0
    audit_sum = {"mean_valid_candidates": 0.0, "mean_top_similarity": 0.0, "mean_absolute_vote": 0.0}
    audit_batches = 0
    for cursor in range(0, len(starts), 16):
        selected = starts[cursor:cursor + 16]
        x = np.stack([bits[start:start + WINDOW_BITS] for start in selected])
        p = np.stack([phases[start:start + WINDOW_BITS] for start in selected])
        y = np.stack([
            bits[start + MEMORY_BITS:start + MEMORY_BITS + SCORE_BITS]
            for start in selected
        ])
        base = np.stack([
            base_logit[start + MEMORY_BITS:start + MEMORY_BITS + SCORE_BITS]
            for start in selected
        ])
        tensor_x = torch.from_numpy(x).to(device=device, dtype=torch.float32)
        tensor_p = torch.from_numpy(p).to(device=device, dtype=torch.uint8)
        residual, audit = model(tensor_x, tensor_p)
        tensor_y = torch.from_numpy(y).to(device=device, dtype=torch.float32)
        tensor_base = torch.from_numpy(base).to(device=device, dtype=torch.float32)
        for index, weight in enumerate(core.RESIDUAL_WEIGHTS):
            logits = tensor_base + float(weight) * residual
            losses[index] += float(
                F.binary_cross_entropy_with_logits(logits, tensor_y, reduction="sum").item()
                / math.log(2.0)
            )
        for key in audit_sum:
            audit_sum[key] += float(audit[key].item())
        audit_batches += 1
        scored_bits += int(tensor_y.numel())
    effective_characters = characters * scored_bits / max(len(bits), 1)
    return {
        "bpc_by_residual_weight": {
            str(float(weight)): float(losses[index] / effective_characters)
            for index, weight in enumerate(core.RESIDUAL_WEIGHTS)
        },
        "resonance_audit": {key: value / max(audit_batches, 1) for key, value in audit_sum.items()},
        "scored_bits": scored_bits,
        "effective_characters": float(effective_characters),
        "finite": bool(np.isfinite(losses).all() and all(np.isfinite(v) for v in audit_sum.values())),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("resonance", "local"), required=True)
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
    core.seed_all(SEED)
    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    core.CHANNELS = CHANNELS
    with np.load(CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_val = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    base_train = all_train[:BASE_CHARS]
    circuit_train = all_train[BASE_CHARS:BASE_CHARS + CIRCUIT_CHARS]
    calibration = all_val[CALIBRATION_SLICE[0]:CALIBRATION_SLICE[1]]
    test = all_val[TEST_SLICE[0]:TEST_SLICE[1]]
    codes, lengths, code_audit = g713.true_codewords(chars)
    phases_by_token = canonical.phase.phase_lookup(codes, lengths)
    tables = g713.train_tables_variable(base_train, codes, lengths, TABLE_BITS)
    *base_arrays, base_stats = tables
    circuit_bits, circuit_phases, circuit_p, circuit_invalid = phasecore.encode_with_base_and_phase(
        circuit_train, codes, lengths, phases_by_token, *base_arrays, base_stats,
    )
    cal_bits, cal_phases, cal_p, cal_invalid = phasecore.encode_with_base_and_phase(
        calibration, codes, lengths, phases_by_token, *base_arrays, base_stats,
    )
    test_bits, test_phases, test_p, test_invalid = phasecore.encode_with_base_and_phase(
        test, codes, lengths, phases_by_token, *base_arrays, base_stats,
    )
    if circuit_invalid or cal_invalid or test_invalid:
        raise RuntimeError("phase lookup missed an executable bit")
    to_logit = lambda p: np.log(
        np.clip(p, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - p, 1e-6, 1.0)
    ).astype(np.float32)
    circuit_logit = to_logit(circuit_p)
    cal_logit = to_logit(cal_p)
    test_logit = to_logit(test_p)
    model = BinaryResonanceMemory(args.mode == "resonance").to(device)
    audit = parameter_audit(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=core.WEIGHT_DECAY)
    rng = np.random.default_rng(SEED)
    history = []
    print(
        f"[BRM10-{args.mode}] device={torch.cuda.get_device_name(device)} "
        f"bits={len(circuit_bits):,} steps={args.steps:,} params={audit['total_train_parameters']:,}",
        flush=True,
    )
    model.train()
    for step in range(args.steps):
        if step < WARMUP_STEPS:
            lr = LEARNING_RATE * max((step + 1) / WARMUP_STEPS, 1e-3)
        else:
            progress = (step - WARMUP_STEPS) / max(args.steps - WARMUP_STEPS, 1)
            lr = LEARNING_RATE * 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, p, target, base = make_batch(circuit_bits, circuit_phases, circuit_logit, rng, device)
        optimizer.zero_grad(set_to_none=True)
        residual, resonance_audit = model(x, p)
        loss = F.binary_cross_entropy_with_logits(base + residual, target)
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite loss at step {step + 1}")
        loss.backward()
        gradient = float(torch.nn.utils.clip_grad_norm_(model.parameters(), core.GRAD_CLIP).item())
        optimizer.step()
        clamp_latents(model)
        if (step + 1) % 500 == 0 or step == 0 or step + 1 == args.steps:
            row = {
                "step": float(step + 1),
                "loss_bits_per_bit": float(loss.item() / math.log(2.0)),
                "gradient_norm": gradient,
                "learning_rate": lr,
                "cache_gain": float(model.cache_gain.detach().item()),
                "mean_valid_candidates": float(resonance_audit["mean_valid_candidates"].detach().item()),
                "mean_absolute_vote": float(resonance_audit["mean_absolute_vote"].detach().item()),
            }
            history.append(row)
            print(
                f"[BRM10-{args.mode}] {step + 1}/{args.steps} "
                f"bit_ce={row['loss_bits_per_bit']:.5f} cache={row['cache_gain']:.3f}",
                flush=True,
            )
    calibration_eval = evaluate(model, cal_bits, cal_phases, cal_logit, len(calibration), device)
    selected_weight = min(
        core.RESIDUAL_WEIGHTS,
        key=lambda weight: (calibration_eval["bpc_by_residual_weight"][str(float(weight))], weight),
    )
    test_eval = evaluate(model, test_bits, test_phases, test_logit, len(test), device)
    base_bpc = test_eval["bpc_by_residual_weight"]["0.0"]
    final_bpc = test_eval["bpc_by_residual_weight"][str(float(selected_weight))]
    checkpoint = {
        "schema": "GLIM4_01_BINARY_RESONANCE_MEMORY_10M_CHECKPOINT_V1",
        "mode": args.mode,
        "state_dict": model.state_dict(),
        "configuration": {"channels": CHANNELS, "key_bits": KEY_BITS, "memory_bits": MEMORY_BITS},
        "code_sha256": provenance.sha256_file(Path(__file__)),
    }
    torch.save(checkpoint, args.checkpoint)
    result = {
        "schema": "GLIM4_01_BINARY_RESONANCE_MEMORY_10M_V1",
        "mode": args.mode,
        "verdict": "MEASURED_TRUE_INTERNAL_RESONANCE_CONTROL",
        "device": {
            "cuda_index": args.device,
            "name": torch.cuda.get_device_name(device),
            "total_memory": int(torch.cuda.get_device_properties(device).total_memory),
        },
        "configuration": {
            "base_train_chars": len(base_train),
            "circuit_train_chars": len(circuit_train),
            "circuit_train_bits": len(circuit_bits),
            "calibration_slice": list(CALIBRATION_SLICE),
            "test_slice": list(TEST_SLICE),
            "base_table_bits": TABLE_BITS,
            "channels": CHANNELS,
            "local_dilations": list(LOCAL_DILATIONS),
            "local_receptive_bits": sum(LOCAL_DILATIONS) + 1,
            "key_bits": KEY_BITS,
            "memory_bits": MEMORY_BITS,
            "minimum_distance_bits": MINIMUM_DISTANCE,
            "top_k": TOP_K,
            "batch_size": BATCH_SIZE,
            "score_bits": SCORE_BITS,
            "train_steps": args.steps,
            "scored_training_bits": args.steps * BATCH_SIZE * SCORE_BITS,
            "target_exposure_ratio": args.steps * BATCH_SIZE * SCORE_BITS / len(circuit_bits),
        },
        "parameters": audit,
        "selected_residual_weight": float(selected_weight),
        "learned_cache_gain": float(model.cache_gain.detach().item()),
        "base_bpc": float(base_bpc),
        "final_bpc": float(final_bpc),
        "gain_over_base_bpc": float(base_bpc - final_bpc),
        "calibration": calibration_eval,
        "test": test_eval,
        "history": history,
        "finite": bool(calibration_eval["finite"] and test_eval["finite"]),
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "core_sha256": provenance.sha256_file(Path(core.__file__)),
            "phase_source_sha256": provenance.sha256_file(Path(phasecore.__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "parent_full_sha256": provenance.sha256_file(PARENT_FULL),
            "parent_local_sha256": provenance.sha256_file(PARENT_LOCAL),
            "cache_sha256": provenance.sha256_file(CACHE),
            "base_train_sha256": provenance.array_sha256(base_train),
            "circuit_train_sha256": provenance.array_sha256(circuit_train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "checkpoint_path": str(args.checkpoint.resolve()),
            "checkpoint_sha256": core.sha256_file(args.checkpoint),
            "code_audit": code_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "claim_boundary": "10M TRUE resonance/cache-off gate; no controls/40M/packed-speed/model victory claim",
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[BRM10-{args.mode}] base={base_bpc:.6f} final={final_bpc:.6f} "
        f"gain={base_bpc - final_bpc:+.6f} weight={float(selected_weight):.2f} "
        f"cache={float(model.cache_gain.detach().item()):.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
