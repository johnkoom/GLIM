#!/usr/bin/env python3
"""Synthetic learnability gate for XNOR-popcount Boolean-MUX recurrence."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_TO_02_BOOLEAN_STATE_GATE.json"
SCHEMA = "GLIM4_01_TO_02_BOOLEAN_STATE_GATE_V1"
SEED = 40_102_001
TASKS = ("COPY32", "XOR7_31", "PREFIX_PARITY")


class BinarySTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(value)
        return torch.where(value >= 0.0, torch.ones_like(value), -torch.ones_like(value))

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        (value,) = ctx.saved_tensors
        return (gradient * (value.abs() <= 1.0).to(gradient.dtype),)


def binary(value: torch.Tensor) -> torch.Tensor:
    return BinarySTE.apply(value)


class BooleanMuxCell(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.hidden = hidden
        self.proposal_weight = nn.Parameter(torch.empty(hidden, hidden + 1))
        self.gate_weight = nn.Parameter(torch.empty(hidden, hidden + 1))
        self.proposal_bias = nn.Parameter(torch.zeros(hidden))
        self.gate_bias = nn.Parameter(torch.zeros(hidden))
        self.read_weight = nn.Parameter(torch.empty(1, hidden))
        self.read_scale = nn.Parameter(torch.tensor(1.0))
        self.read_bias = nn.Parameter(torch.tensor(0.0))
        nn.init.normal_(self.proposal_weight, std=0.12)
        nn.init.normal_(self.gate_weight, std=0.12)
        nn.init.normal_(self.read_weight, std=0.12)

    def step(self, bit: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        source = torch.cat((state, bit), dim=1)
        normalizer = math.sqrt(source.shape[1])
        proposal = binary(
            F.linear(source, binary(self.proposal_weight), self.proposal_bias)
            / normalizer
        )
        gate = binary(
            F.linear(source, binary(self.gate_weight), self.gate_bias)
            / normalizer
        )
        return 0.5 * ((1.0 + gate) * proposal + (1.0 - gate) * state)

    def read(self, state: torch.Tensor) -> torch.Tensor:
        value = F.linear(state, binary(self.read_weight)).squeeze(1)
        return self.read_scale.abs() * value / math.sqrt(self.hidden) + self.read_bias

    def forward(self, bits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        state = -torch.ones(bits.shape[0], self.hidden, device=bits.device)
        logits = []
        for position in range(bits.shape[1]):
            state = self.step(bits[:, position : position + 1], state)
            logits.append(self.read(state))
        return torch.stack(logits, dim=1), state


def batch_for_task(
    task: str, batch: int, length: int, generator: torch.Generator, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    zero_one = torch.randint(
        0, 2, (batch, length), generator=generator, device=device
    )
    bits = zero_one.float() * 2.0 - 1.0
    targets = torch.zeros(batch, length, device=device)
    mask = torch.zeros(batch, length, dtype=torch.bool, device=device)
    if task == "COPY32":
        targets[:, 32:] = zero_one[:, :-32]
        mask[:, 32:] = True
    elif task == "XOR7_31":
        targets[:, 31:] = torch.logical_xor(
            zero_one[:, 24:-7].bool(), zero_one[:, :-31].bool()
        ).float()
        mask[:, 31:] = True
    elif task == "PREFIX_PARITY":
        targets = (torch.cumsum(zero_one, dim=1) % 2).float()
        mask[:, 1:] = True
    else:
        raise ValueError(task)
    return bits, targets, mask


def train_task(
    task: str, args: argparse.Namespace, device: torch.device, task_seed: int,
) -> dict[str, Any]:
    torch.manual_seed(task_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(task_seed)
    train_generator = torch.Generator(device=device).manual_seed(task_seed + 1)
    test_generator = torch.Generator(device=device).manual_seed(task_seed + 2)
    model = BooleanMuxCell(args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0)
    curve = []
    for step in range(1, args.steps + 1):
        bits, targets, mask = batch_for_task(
            task, args.batch_size, args.sequence_length, train_generator, device
        )
        optimizer.zero_grad(set_to_none=True)
        logits, state = model(bits)
        loss = F.binary_cross_entropy_with_logits(logits[mask], targets[mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step in (1, args.steps // 4, args.steps // 2, 3 * args.steps // 4, args.steps):
            accuracy = ((logits[mask] >= 0.0) == targets[mask].bool()).float().mean()
            curve.append({
                "step": step,
                "loss_bits": float(loss.detach() / math.log(2.0)),
                "train_accuracy": float(accuracy.detach()),
            })
    with torch.no_grad():
        bits, targets, mask = batch_for_task(
            task, args.test_batch_size, args.sequence_length,
            test_generator, device,
        )
        logits, state = model(bits)
        loss = F.binary_cross_entropy_with_logits(logits[mask], targets[mask])
        accuracy = ((logits[mask] >= 0.0) == targets[mask].bool()).float().mean()
        binary_state = bool(torch.all((state == -1.0) | (state == 1.0)).item())
        binary_weights = all(bool(torch.all(
            (binary(parameter) == -1.0) | (binary(parameter) == 1.0)
        ).item()) for name, parameter in model.named_parameters() if "weight" in name)
        finite = all(bool(torch.isfinite(parameter).all().item()) for parameter in model.parameters())
    return {
        "task": task,
        "test_accuracy": float(accuracy),
        "test_loss_bits": float(loss / math.log(2.0)),
        "binary_final_state": binary_state,
        "binary_forward_weights": binary_weights,
        "finite_parameters": finite,
        "curve": curve,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }


def xnor_audit(device: torch.device) -> dict[str, Any]:
    generator = torch.Generator(device=device).manual_seed(SEED + 999)
    left = torch.randint(0, 2, (128, 65), generator=generator, device=device) * 2 - 1
    right = torch.randint(0, 2, (128, 65), generator=generator, device=device) * 2 - 1
    dot = (left * right).sum(dim=1)
    xnor = 2 * (left == right).sum(dim=1) - left.shape[1]
    return {
        "tested": len(left),
        "mismatches": int((dot != xnor).sum().item()),
        "exact": bool(torch.equal(dot, xnor)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--test-batch-size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    started = time.perf_counter()
    audit = xnor_audit(device)
    tasks = {}
    for index, task in enumerate(TASKS):
        print(f"[BOOLEAN-STATE] train {task}", flush=True)
        tasks[task] = train_task(task, args, device, SEED + 100 * index)
        print(
            f"[{task}] accuracy={tasks[task]['test_accuracy']:.6f} "
            f"bits={tasks[task]['test_loss_bits']:.6f}", flush=True,
        )
    gates = {
        "xnor_exact": audit["exact"],
        "all_task_accuracy_ge_0_98": all(
            row["test_accuracy"] >= 0.98 for row in tasks.values()
        ),
        "all_states_binary": all(row["binary_final_state"] for row in tasks.values()),
        "all_forward_weights_binary": all(
            row["binary_forward_weights"] for row in tasks.values()
        ),
        "all_finite": all(row["finite_parameters"] for row in tasks.values()),
    }
    verdict = (
        "PASS_BOOLEAN_STATE_GATE_BUILD_NATURAL_GLIM_MODEL"
        if all(gates.values()) else "KILL_BOOLEAN_MUX_RECURRENCE"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {"output": str(args.output)},
        "algorithm": {
            "state": "binary -1/+1",
            "linear": "XNOR-popcount identity",
            "update": "binary proposal selected by binary Boolean MUX gate",
            "training": "real shadow weights, binary forward, straight-through gradient",
            "readout": "binary XNOR weight plus one scale and bias",
        },
        "device": {
            "requested": args.device,
            "name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "xnor_audit": audit,
        "tasks": tasks,
        "gates": gates,
        "provenance": {"code_sha256": provenance.sha256_file(Path(__file__))},
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
