#!/usr/bin/env python3
"""Binary dilated GLIM bitflow with deterministic grammar-phase input bits."""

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
from numba import njit

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BINARY_DILATED_BITFLOW_CIRCUIT_LOCAL as core
import GLIM4_01_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT_AUDIT as canonical
import GLIM4_01_RAW_CONTEXT_TREE_MIXER_LOCAL as raw
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = core.CACHE
PARENT_FULL = ROOT / "GLIM4_01_BINARY_DILATED_BITFLOW_SCALE_10M_FULL.json"
PARENT_LOCAL = ROOT / "GLIM4_01_BINARY_DILATED_BITFLOW_SCALE_10M_LOCAL_CONTROL.json"
DESIGN = ROOT / "GLIM4_01_PHASE_PARSED_BINARY_BITFLOW_10M_사전설계.md"
BASE_CHARS = 5_000_000
CIRCUIT_CHARS = 5_000_000
TABLE_BITS = 25
CALIBRATION_SLICE = (637_500, 650_000)
TEST_SLICE = (650_000, 700_000)
CHANNELS = 128
INPUT_BITS = 7
BATCH_SIZE = 16
SCORE_BITS = 1_024
LEARNING_RATE = 1e-3
WARMUP_STEPS = 500
SEED = core.SEED


@njit
def encode_with_base_and_phase(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    phases_by_token: np.ndarray,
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
    phases = np.empty(total_bits, dtype=np.uint8)
    probability = np.empty(total_bits, dtype=np.float32)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    invalid = 0
    for raw_token in ids:
        token = int(raw_token)
        code = codes[token]
        length = int(lengths[token])
        for prefix, shift in enumerate(range(length - 1, -1, -1)):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            phase = int(phases_by_token[token, prefix])
            if phase < 0:
                invalid += 1
                phase = 0
            probability[cursor] = raw.base_probability_one(
                rolling, bits_seen, keys, used, long_zero, long_one,
                short_zero, short_one, stats,
            )
            bits[cursor] = np.uint8(bit)
            phases[cursor] = np.uint8(phase)
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
            cursor += 1
    return bits, phases, probability, invalid


class PhaseParsedBinaryBitflow(nn.Module):
    def __init__(self, dilations: tuple[int, ...]) -> None:
        super().__init__()
        self.dilations = dilations
        self.input_weight = nn.Parameter(torch.empty(CHANNELS, INPUT_BITS, 1))
        self.input_bias = nn.Parameter(torch.zeros(CHANNELS))
        self.blocks = nn.ModuleList([
            core.BinaryCausalBlock(CHANNELS, dilation, (index * 7 + 1) % CHANNELS)
            for index, dilation in enumerate(dilations)
        ])
        self.output_weight = nn.Parameter(torch.empty(1, CHANNELS, 1))
        self.output_bias = nn.Parameter(torch.zeros(1))
        nn.init.uniform_(self.input_weight, -0.2, 0.2)
        nn.init.uniform_(self.output_weight, -0.1, 0.1)

    def forward(self, bits: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
        bit_plane = bits.unsqueeze(1)
        shifts = torch.arange(6, device=phases.device).view(1, 6, 1)
        phase_planes = ((phases.to(torch.int64).unsqueeze(1) >> shifts) & 1).to(bits.dtype)
        inputs = torch.cat((bit_plane, phase_planes), dim=1).mul(2.0).sub(1.0)
        weight = core.hard_sign(self.input_weight) / math.sqrt(float(INPUT_BITS))
        hidden = core.hard_sign(F.conv1d(inputs, weight, self.input_bias))
        for block in self.blocks:
            hidden = block(hidden)
        output_weight = core.hard_sign(self.output_weight) / math.sqrt(float(CHANNELS))
        residual = F.conv1d(hidden, output_weight, self.output_bias).squeeze(1)
        return 4.0 * torch.tanh(residual / 4.0)


def parameter_audit(model: PhaseParsedBinaryBitflow) -> dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    binary = (
        model.input_weight.numel() + model.output_weight.numel()
        + sum(block.depthwise.numel() + block.pointwise.numel() for block in model.blocks)
    )
    return {
        "total_train_parameters": int(total),
        "binary_forward_parameters": int(binary),
        "threshold_parameters": int(total - binary),
        "packed_binary_parameter_bytes": int(math.ceil(binary / 8)),
    }


def clamp_latents(model: nn.Module) -> None:
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if any(piece in name for piece in ("depthwise", "pointwise", "input_weight", "output_weight")):
                parameter.clamp_(-1.0, 1.0)


def make_batch(bits, phases, base_logit, rng, device):
    window = core.EVAL_CONTEXT + SCORE_BITS
    starts = rng.integers(0, len(bits) - window - 1, size=BATCH_SIZE)
    x = np.stack([bits[start:start + window] for start in starts])
    p = np.stack([phases[start:start + window] for start in starts])
    y = np.stack([bits[start + 1:start + window + 1] for start in starts])
    base = np.stack([base_logit[start + 1:start + window + 1] for start in starts])
    left = core.EVAL_CONTEXT - 1
    right = left + SCORE_BITS
    return (
        torch.from_numpy(x).to(device=device, dtype=torch.float32),
        torch.from_numpy(p).to(device=device, dtype=torch.uint8),
        torch.from_numpy(y[:, left:right]).to(device=device, dtype=torch.float32),
        torch.from_numpy(base[:, left:right]).to(device=device, dtype=torch.float32),
    )


@torch.no_grad()
def evaluate(model, bits, phases, base_logit, characters, device):
    model.eval()
    window = core.EVAL_CONTEXT + SCORE_BITS
    maximum_start = len(bits) - window - 1
    starts = np.arange(0, maximum_start + 1, SCORE_BITS, dtype=np.int64)
    losses = np.zeros(len(core.RESIDUAL_WEIGHTS), dtype=np.float64)
    scored_bits = 0
    for cursor in range(0, len(starts), 8):
        selected = starts[cursor:cursor + 8]
        x = np.stack([bits[start:start + window] for start in selected])
        p = np.stack([phases[start:start + window] for start in selected])
        y = np.stack([
            bits[start + core.EVAL_CONTEXT:start + core.EVAL_CONTEXT + SCORE_BITS]
            for start in selected
        ])
        base = np.stack([
            base_logit[start + core.EVAL_CONTEXT:start + core.EVAL_CONTEXT + SCORE_BITS]
            for start in selected
        ])
        tensor_x = torch.from_numpy(x).to(device=device, dtype=torch.float32)
        tensor_p = torch.from_numpy(p).to(device=device, dtype=torch.uint8)
        residual = model(tensor_x, tensor_p)[:, core.EVAL_CONTEXT - 1:core.EVAL_CONTEXT - 1 + SCORE_BITS]
        tensor_y = torch.from_numpy(y).to(device=device, dtype=torch.float32)
        tensor_base = torch.from_numpy(base).to(device=device, dtype=torch.float32)
        for index, weight in enumerate(core.RESIDUAL_WEIGHTS):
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
            for index, weight in enumerate(core.RESIDUAL_WEIGHTS)
        },
        "scored_bits": scored_bits,
        "effective_characters": float(effective_characters),
        "finite": bool(np.isfinite(losses).all()),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("full", "local"), required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=0)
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
    core.BATCH_SIZE = BATCH_SIZE
    core.SCORE_BITS = SCORE_BITS
    core.LEARNING_RATE = LEARNING_RATE
    core.WARMUP_STEPS = WARMUP_STEPS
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
    circuit_bits, circuit_phases, circuit_p, circuit_invalid = encode_with_base_and_phase(
        circuit_train, codes, lengths, phases_by_token, *base_arrays, base_stats,
    )
    cal_bits, cal_phases, cal_p, cal_invalid = encode_with_base_and_phase(
        calibration, codes, lengths, phases_by_token, *base_arrays, base_stats,
    )
    test_bits, test_phases, test_p, test_invalid = encode_with_base_and_phase(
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
    dilations = core.FULL_DILATIONS if args.mode == "full" else core.LOCAL_DILATIONS
    model = PhaseParsedBinaryBitflow(dilations).to(device)
    audit = parameter_audit(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=core.WEIGHT_DECAY)
    default_steps = math.ceil(len(circuit_bits) / (BATCH_SIZE * SCORE_BITS))
    steps = args.steps if args.steps > 0 else default_steps
    rng = np.random.default_rng(SEED)
    history = []
    print(
        f"[PPBB10-{args.mode}] device={torch.cuda.get_device_name(device)} "
        f"bits={len(circuit_bits):,} steps={steps:,} params={audit['total_train_parameters']:,}",
        flush=True,
    )
    model.train()
    for step in range(steps):
        lr = core.learning_rate(step, steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, p, target, base = make_batch(circuit_bits, circuit_phases, circuit_logit, rng, device)
        optimizer.zero_grad(set_to_none=True)
        residual = model(x, p)[:, core.EVAL_CONTEXT - 1:core.EVAL_CONTEXT - 1 + SCORE_BITS]
        loss = F.binary_cross_entropy_with_logits(base + residual, target)
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite loss at step {step + 1}")
        loss.backward()
        gradient = float(torch.nn.utils.clip_grad_norm_(model.parameters(), core.GRAD_CLIP).item())
        optimizer.step()
        clamp_latents(model)
        if (step + 1) % 500 == 0 or step == 0 or step + 1 == steps:
            row = {
                "step": float(step + 1),
                "loss_bits_per_bit": float(loss.item() / math.log(2.0)),
                "gradient_norm": gradient,
                "learning_rate": lr,
            }
            history.append(row)
            print(f"[PPBB10-{args.mode}] {step + 1}/{steps} bit_ce={row['loss_bits_per_bit']:.5f}", flush=True)
    calibration_eval = evaluate(model, cal_bits, cal_phases, cal_logit, len(calibration), device)
    selected_weight = min(
        core.RESIDUAL_WEIGHTS,
        key=lambda weight: (calibration_eval["bpc_by_residual_weight"][str(float(weight))], weight),
    )
    test_eval = evaluate(model, test_bits, test_phases, test_logit, len(test), device)
    base_bpc = test_eval["bpc_by_residual_weight"]["0.0"]
    final_bpc = test_eval["bpc_by_residual_weight"][str(float(selected_weight))]
    checkpoint = {
        "schema": "GLIM4_01_PHASE_PARSED_BINARY_BITFLOW_10M_CHECKPOINT_V1",
        "mode": args.mode,
        "channels": CHANNELS,
        "dilations": dilations,
        "input_bits": INPUT_BITS,
        "state_dict": model.state_dict(),
        "code_sha256": provenance.sha256_file(Path(__file__)),
    }
    torch.save(checkpoint, args.checkpoint)
    result = {
        "schema": "GLIM4_01_PHASE_PARSED_BINARY_BITFLOW_10M_V1",
        "mode": args.mode,
        "verdict": "MEASURED_TRUE_INTERNAL_PHASE_PARSED_CONTROL",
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
            "input_bits": INPUT_BITS,
            "input_contract": "current raw bit + six deterministic GLIM grammar-phase bits",
            "dilations": list(dilations),
            "receptive_field_bits": sum(dilations) + 1,
            "train_steps": steps,
            "scored_training_bits": steps * BATCH_SIZE * SCORE_BITS,
            "target_exposure_ratio": steps * BATCH_SIZE * SCORE_BITS / len(circuit_bits),
        },
        "parameters": audit,
        "selected_residual_weight": float(selected_weight),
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
        "claim_boundary": "10M TRUE phase-parsed full/local gate; no controls/40M/packed-speed/model victory claim",
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[PPBB10-{args.mode}] base={base_bpc:.6f} final={final_bpc:.6f} "
        f"gain={base_bpc - final_bpc:+.6f} weight={float(selected_weight):.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
