#!/usr/bin/env python3
"""Fixed-size phase-conditioned operator flow over raw executable GLIM bits."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BINARY_DILATED_BITFLOW_CIRCUIT_LOCAL as core
import GLIM4_01_PHASE_TIED_PREFIX_RESIDUAL_CIRCUIT_AUDIT as phase_source
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = core.CACHE
DESIGN = ROOT / "GLIM4_01_SHARED_OPERATOR_FLOW_사전설계.md"
SYNTHETIC_OUTPUT = ROOT / "GLIM4_01_SHARED_OPERATOR_FLOW_SYNTHETIC_GATE.json"
STATE = 128
RANK = 32
PHASES = phase_source.PHASES
SYNTHETIC_SEQUENCE = 96
SYNTHETIC_BATCH = 256
SYNTHETIC_STEPS = 1_200
STREAM_BITS = 256
STREAMS = 64
EPOCHS = 8
LEARNING_RATE = 1e-3
TEST_CHARS = 25_000
SEED = 40_101_707


@njit
def encode_bits_and_phases(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    phase_lookup: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    total = 0
    for raw_token in ids:
        total += int(lengths[int(raw_token)])
    bits = np.empty(total, dtype=np.uint8)
    phases = np.empty(total, dtype=np.uint8)
    cursor = 0
    for raw_token in ids:
        token = int(raw_token)
        code = codes[token]
        length = int(lengths[token])
        for prefix, shift in enumerate(range(length - 1, -1, -1)):
            bits[cursor] = np.uint8((code >> np.uint64(shift)) & np.uint64(1))
            phases[cursor] = np.uint8(phase_lookup[token, prefix])
            cursor += 1
    return bits, phases


class SharedOperatorFlow(nn.Module):
    def __init__(self, phases: int = PHASES, state: int = STATE, rank: int = RANK) -> None:
        super().__init__()
        self.phases = phases
        self.state_size = state
        self.rank = rank
        self.down = nn.Parameter(torch.empty(state, rank))
        self.up = nn.Parameter(torch.empty(rank, state))
        self.factor = nn.Parameter(torch.empty(phases * 2, rank))
        self.event_bias = nn.Parameter(torch.empty(phases * 2, state))
        self.readout = nn.Parameter(torch.empty(phases, state))
        self.readout_bias = nn.Parameter(torch.zeros(phases))
        self.initial = nn.Parameter(torch.empty(state))
        nn.init.normal_(self.down, std=0.05)
        nn.init.normal_(self.up, std=0.05)
        nn.init.normal_(self.factor, std=0.10)
        nn.init.normal_(self.event_bias, std=0.02)
        nn.init.normal_(self.readout, std=0.02)
        nn.init.normal_(self.initial, std=0.02)

    def initial_state(self, batch: int, device: torch.device) -> torch.Tensor:
        return self.initial.to(device).unsqueeze(0).expand(batch, -1)

    def forward(
        self,
        bits: torch.Tensor,
        input_phases: torch.Tensor,
        output_phases: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if state is None:
            state = self.initial_state(bits.shape[0], bits.device)
        logits: list[torch.Tensor] = []
        h = state
        scale = math.sqrt(float(self.state_size))
        for position in range(bits.shape[1]):
            event = input_phases[:, position].long() * 2 + bits[:, position].long()
            latent = h @ self.down
            delta = (latent * self.factor[event]) @ self.up + self.event_bias[event]
            h = h + torch.tanh(delta)
            h = h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + 1.0e-5)
            out_phase = output_phases[:, position].long()
            logit = (h * self.readout[out_phase]).sum(dim=-1) / scale
            logit = logit + self.readout_bias[out_phase]
            logits.append(logit)
        return torch.stack(logits, dim=1), h


def synthetic_batch(
    task: str,
    batch: int,
    length: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bits = torch.randint(0, 2, (batch, length), generator=generator, device=device)
    target = torch.zeros_like(bits)
    mask = torch.zeros_like(bits, dtype=torch.bool)
    if task == "COPY32":
        target[:, 32:] = bits[:, :-32]
        mask[:, 32:] = True
    elif task == "XOR7_31":
        target[:, 31:] = torch.logical_xor(bits[:, 24:-7].bool(), bits[:, :-31].bool()).long()
        mask[:, 31:] = True
    elif task == "PREFIX_PARITY":
        target = torch.cumsum(bits, dim=1).remainder(2)
        mask[:] = True
    else:
        raise ValueError(task)
    return bits, target, mask


def train_synthetic_task(task: str, device: torch.device, seed_offset: int) -> dict[str, Any]:
    torch.manual_seed(SEED + seed_offset)
    generator = torch.Generator(device=device).manual_seed(SEED + seed_offset + 10_000)
    model = SharedOperatorFlow(phases=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    curve: list[dict[str, float]] = []
    started = time.perf_counter()
    phases = torch.zeros((SYNTHETIC_BATCH, SYNTHETIC_SEQUENCE), dtype=torch.long, device=device)
    for step in range(1, SYNTHETIC_STEPS + 1):
        bits, target, mask = synthetic_batch(
            task, SYNTHETIC_BATCH, SYNTHETIC_SEQUENCE, generator, device,
        )
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(bits, phases, phases)
        loss = F.binary_cross_entropy_with_logits(logits[mask], target[mask].float())
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 200 == 0 or step == SYNTHETIC_STEPS:
            with torch.no_grad():
                accuracy = ((logits[mask] >= 0) == target[mask].bool()).float().mean()
            curve.append({
                "step": step,
                "loss_bits": float(loss.detach() / math.log(2.0)),
                "accuracy": float(accuracy),
                "gradient_norm": float(gradient_norm),
            })
            print(
                f"[SOF-{task} {step}/{SYNTHETIC_STEPS}] "
                f"loss={curve[-1]['loss_bits']:.6f} acc={curve[-1]['accuracy']:.6f}",
                flush=True,
            )
    with torch.no_grad():
        test_bits, test_target, test_mask = synthetic_batch(
            task, 1_024, 256, generator, device,
        )
        test_phases = torch.zeros_like(test_bits)
        logits, _ = model(test_bits, test_phases, test_phases)
        test_loss = F.binary_cross_entropy_with_logits(
            logits[test_mask], test_target[test_mask].float(),
        )
        test_accuracy = ((logits[test_mask] >= 0) == test_target[test_mask].bool()).float().mean()
    return {
        "task": task,
        "test_accuracy": float(test_accuracy),
        "test_loss_bits": float(test_loss / math.log(2.0)),
        "finite": bool(
            torch.isfinite(test_loss)
            and all(torch.isfinite(parameter).all() for parameter in model.parameters())
        ),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "curve": curve,
        "elapsed_seconds": time.perf_counter() - started,
    }


def run_synthetic(device: torch.device) -> None:
    if SYNTHETIC_OUTPUT.exists():
        raise FileExistsError(SYNTHETIC_OUTPUT)
    started = time.perf_counter()
    tasks = {
        task: train_synthetic_task(task, device, index * 1_000)
        for index, task in enumerate(("COPY32", "XOR7_31", "PREFIX_PARITY"))
    }
    gates = {
        "all_accuracy_ge_0_98": all(row["test_accuracy"] >= 0.98 for row in tasks.values()),
        "all_finite": all(row["finite"] for row in tasks.values()),
        "parameters_lt_1m": max(row["parameters"] for row in tasks.values()) < 1_000_000,
    }
    verdict = "PASS_SHARED_OPERATOR_FLOW_TO_LANGUAGE" if all(gates.values()) else "KILL_SHARED_OPERATOR_FLOW"
    result = {
        "schema": "GLIM4_01_SHARED_OPERATOR_FLOW_SYNTHETIC_V1",
        "verdict": verdict,
        "configuration": {
            "state": STATE,
            "rank": RANK,
            "sequence": SYNTHETIC_SEQUENCE,
            "batch": SYNTHETIC_BATCH,
            "steps": SYNTHETIC_STEPS,
            "learning_rate": LEARNING_RATE,
        },
        "algorithm": {
            "state": "fixed-size continuous predictive state",
            "transition": "shared low-rank noncommuting operator selected by raw bit and deterministic phase",
            "per_context_table": False,
        },
        "tasks": tasks,
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "device": {
            "requested": str(device),
            "name": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    SYNTHETIC_OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SOF-SYNTHETIC] {verdict}", flush=True)


def stream_indices(total_bits: int) -> tuple[torch.Tensor, int]:
    stream_length = (total_bits - 1) // STREAMS
    starts = torch.arange(STREAMS, dtype=torch.long) * stream_length
    return starts, stream_length


def train_language_model(
    bits: np.ndarray,
    phases: np.ndarray,
    device: torch.device,
) -> tuple[SharedOperatorFlow, list[dict[str, float]], float]:
    torch.manual_seed(SEED)
    model = SharedOperatorFlow().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    bit_tensor = torch.from_numpy(bits.astype(np.int64, copy=False)).to(device)
    phase_tensor = torch.from_numpy(phases.astype(np.int64, copy=False)).to(device)
    starts_cpu, stream_length = stream_indices(len(bits))
    starts = starts_cpu.to(device)
    curve: list[dict[str, float]] = []
    started = time.perf_counter()
    step = 0
    for epoch in range(1, EPOCHS + 1):
        state: torch.Tensor | None = None
        epoch_loss = 0.0
        epoch_targets = 0
        for left in range(0, stream_length, STREAM_BITS):
            width = min(STREAM_BITS, stream_length - left)
            if width < 2:
                continue
            offsets = torch.arange(width, device=device)
            positions = starts[:, None] + left + offsets[None, :]
            input_bits = bit_tensor[positions]
            input_phases = phase_tensor[positions]
            output_phases = phase_tensor[positions + 1]
            targets = bit_tensor[positions + 1].float()
            optimizer.zero_grad(set_to_none=True)
            logits, state = model(input_bits, input_phases, output_phases, state)
            if epoch == 1 and left == 0:
                logits_for_loss = logits[:, 64:]
                targets_for_loss = targets[:, 64:]
            else:
                logits_for_loss = logits
                targets_for_loss = targets
            loss = F.binary_cross_entropy_with_logits(logits_for_loss, targets_for_loss)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            state = state.detach()
            step += 1
            values = targets_for_loss.numel()
            epoch_loss += float(loss.detach()) * values
            epoch_targets += values
        row = {
            "epoch": epoch,
            "step": step,
            "train_bits_per_bit": epoch_loss / max(epoch_targets, 1) / math.log(2.0),
            "gradient_norm": float(gradient_norm),
            "elapsed_seconds": time.perf_counter() - started,
        }
        curve.append(row)
        print(
            f"[SOF-LM epoch {epoch}/{EPOCHS}] bit_bpc={row['train_bits_per_bit']:.6f}",
            flush=True,
        )
    return model, curve, time.perf_counter() - started


@torch.no_grad()
def evaluate_language_model(
    model: SharedOperatorFlow,
    bits: np.ndarray,
    phases: np.ndarray,
    characters: int,
    device: torch.device,
) -> tuple[float, float, bool]:
    model.eval()
    bit_tensor = torch.from_numpy(bits.astype(np.int64, copy=False)).to(device)
    phase_tensor = torch.from_numpy(phases.astype(np.int64, copy=False)).to(device)
    state: torch.Tensor | None = None
    loss_sum = 0.0
    scored = 0
    left = 0
    while left < len(bits) - 1:
        width = min(STREAM_BITS, len(bits) - 1 - left)
        input_bits = bit_tensor[left:left + width].unsqueeze(0)
        input_phases = phase_tensor[left:left + width].unsqueeze(0)
        output_phases = phase_tensor[left + 1:left + width + 1].unsqueeze(0)
        targets = bit_tensor[left + 1:left + width + 1].float().unsqueeze(0)
        logits, state = model(input_bits, input_phases, output_phases, state)
        begin = 64 if left == 0 else 0
        if begin < width:
            losses = F.binary_cross_entropy_with_logits(
                logits[:, begin:], targets[:, begin:], reduction="sum",
            )
            loss_sum += float(losses)
            scored += width - begin
        left += width
    loss_bits = loss_sum / math.log(2.0)
    return loss_bits / characters, loss_bits / max(scored, 1), math.isfinite(loss_bits)


def control_codes(
    arm: str,
    chars: list[str],
    train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    if arm == "TRUE":
        return true_codes, true_lengths, true_audit, true_audit
    frequency = np.bincount(train, minlength=len(chars))
    codes, lengths, audit = g713.permuted_codewords(
        true_codes,
        true_lengths,
        chars,
        frequency,
        SEED + (100 if arm == "SHUFFLE" else 200),
        arm == "SHUFFLE",
    )
    return codes, lengths, audit, true_audit


def run_language(args: argparse.Namespace, device: torch.device) -> None:
    output = args.output.resolve()
    checkpoint = args.checkpoint.resolve()
    if output.exists() or checkpoint.exists():
        raise FileExistsError("refusing to overwrite language result/checkpoint")
    with np.load(CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_val = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    train = all_train[:args.train_chars]
    test = all_val[:TEST_CHARS]
    codes, lengths, code_audit, true_audit = control_codes(args.arm, chars, train)
    phases_by_token = phase_source.phase_lookup(codes, lengths)
    train_bits, train_phases = encode_bits_and_phases(train, codes, lengths, phases_by_token)
    test_bits, test_phases = encode_bits_and_phases(test, codes, lengths, phases_by_token)
    started = time.perf_counter()
    model, curve, train_seconds = train_language_model(train_bits, train_phases, device)
    test_bpc, test_bit_bpc, finite = evaluate_language_model(
        model, test_bits, test_phases, len(test), device,
    )
    tables = g713.train_tables_variable(train, codes, lengths, 24)
    baseline = g713.score_tables_variable(test, codes, lengths, *tables)
    order64_raw_bpc = float(baseline[0] / len(test))
    checkpoint_payload = {
        "schema": "GLIM4_01_SHARED_OPERATOR_FLOW_CHECKPOINT_V1",
        "arm": args.arm,
        "train_chars": args.train_chars,
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "state": STATE,
        "rank": RANK,
        "phases": PHASES,
    }
    torch.save(checkpoint_payload, checkpoint)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    result = {
        "schema": "GLIM4_01_SHARED_OPERATOR_FLOW_LANGUAGE_V1",
        "arm": args.arm,
        "configuration": {
            "train_chars": args.train_chars,
            "test_chars": len(test),
            "state": STATE,
            "rank": RANK,
            "phases": PHASES,
            "stream_bits": STREAM_BITS,
            "streams": STREAMS,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
        },
        "algorithm": {
            "input": "raw variable GLIM executable bit plus deterministic semantic phase",
            "transition": "shared low-rank noncommuting operator composition",
            "per_context_table": False,
            "token_embedding_attention_kv_cache": False,
        },
        "metrics": {
            "test_raw_character_bpc": test_bpc,
            "test_raw_bit_bpc": test_bit_bpc,
            "order64_raw_character_bpc": order64_raw_bpc,
            "gap_to_order64_bpc": test_bpc - order64_raw_bpc,
            "parameters": parameters,
            "checkpoint_bytes": checkpoint.stat().st_size,
            "finite": finite,
            "curve": curve,
        },
        "device": {
            "requested": str(device),
            "name": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "cache_sha256": provenance.sha256_file(CACHE),
            "train_sha256": provenance.array_sha256(train),
            "test_sha256": provenance.array_sha256(test),
            "train_bit_sha256": provenance.array_sha256(train_bits),
            "test_bit_sha256": provenance.array_sha256(test_bits),
            "code_audit": code_audit,
            "true_code_audit": true_audit,
            "checkpoint_sha256": provenance.sha256_file(checkpoint),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "train_seconds": train_seconds,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[SOF-{args.arm}] raw={test_bpc:.6f} order64={order64_raw_bpc:.6f} "
        f"gap={test_bpc - order64_raw_bpc:+.6f}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("synthetic", "language"), required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--arm", choices=("TRUE", "SHUFFLE", "TOKEN"))
    parser.add_argument("--train-chars", type=int, default=100_000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.mode == "language" and (args.arm is None or args.output is None or args.checkpoint is None):
        parser.error("language mode requires --arm --output --checkpoint")
    return args


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(args.device)
    torch.set_float32_matmul_precision("high")
    if args.mode == "synthetic":
        run_synthetic(device)
    else:
        run_language(args, device)


if __name__ == "__main__":
    main()
