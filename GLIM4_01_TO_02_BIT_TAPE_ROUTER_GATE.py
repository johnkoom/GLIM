#!/usr/bin/env python3
"""Synthetic gate for a lossless bit tape plus binary XNOR law router."""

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

from GLIM4_01_TO_02_BOOLEAN_STATE_GATE import binary
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_TO_02_BIT_TAPE_ROUTER_GATE.json"
SCHEMA = "GLIM4_01_TO_02_BIT_TAPE_ROUTER_GATE_V1"
SEED = 40_102_002
TASKS = ("COPY32", "XOR7_31", "MAJORITY64")
LAGS = (1, 2, 4, 8, 16, 32, 64)


def relation_tape(bits: torch.Tensor) -> torch.Tensor:
    rows = [bits]
    for lag in LAGS:
        shifted = -torch.ones_like(bits)
        shifted[:, lag:] = bits[:, :-lag]
        rows.append(-(bits * shifted))
    return torch.cat(rows, dim=1)


class BinaryTapeRouter(nn.Module):
    def __init__(self, inputs: int, hidden: int) -> None:
        super().__init__()
        self.first_weight = nn.Parameter(torch.empty(hidden, inputs))
        self.first_bias = nn.Parameter(torch.zeros(hidden))
        self.second_weight = nn.Parameter(torch.empty(hidden, hidden))
        self.second_bias = nn.Parameter(torch.zeros(hidden))
        self.read_weight = nn.Parameter(torch.empty(1, hidden))
        self.read_scale = nn.Parameter(torch.tensor(1.0))
        self.read_bias = nn.Parameter(torch.tensor(0.0))
        nn.init.normal_(self.first_weight, std=0.08)
        nn.init.normal_(self.second_weight, std=0.08)
        nn.init.normal_(self.read_weight, std=0.08)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        first = binary(
            F.linear(features, binary(self.first_weight), self.first_bias)
            / math.sqrt(features.shape[1])
        )
        second = binary(
            F.linear(first, binary(self.second_weight), self.second_bias)
            / math.sqrt(first.shape[1])
        )
        score = F.linear(second, binary(self.read_weight)).squeeze(1)
        logit = self.read_scale.abs() * score / math.sqrt(second.shape[1]) + self.read_bias
        return logit, second


def task_batch(
    task: str, batch: int, length: int, generator: torch.Generator, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    zero_one = torch.randint(0, 2, (batch, length), generator=generator, device=device)
    bits = zero_one.float() * 2.0 - 1.0
    if task == "COPY32":
        target = zero_one[:, -32].float()
    elif task == "XOR7_31":
        target = torch.logical_xor(
            zero_one[:, -7].bool(), zero_one[:, -31].bool()
        ).float()
    elif task == "MAJORITY64":
        target = (zero_one[:, -64:].sum(dim=1) >= 32).float()
    else:
        raise ValueError(task)
    return relation_tape(bits), target


def train_task(
    task: str, args: argparse.Namespace, device: torch.device, task_seed: int,
) -> dict[str, Any]:
    torch.manual_seed(task_seed)
    torch.cuda.manual_seed_all(task_seed)
    train_generator = torch.Generator(device=device).manual_seed(task_seed + 1)
    test_generator = torch.Generator(device=device).manual_seed(task_seed + 2)
    inputs = args.sequence_length * (1 + len(LAGS))
    model = BinaryTapeRouter(inputs, args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0)
    curve = []
    for step in range(1, args.steps + 1):
        features, target = task_batch(
            task, args.batch_size, args.sequence_length, train_generator, device
        )
        optimizer.zero_grad(set_to_none=True)
        logit, state = model(features)
        loss = F.binary_cross_entropy_with_logits(logit, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step in (1, args.steps // 4, args.steps // 2, 3 * args.steps // 4, args.steps):
            accuracy = ((logit >= 0.0) == target.bool()).float().mean()
            curve.append({
                "step": step,
                "loss_bits": float(loss.detach() / math.log(2.0)),
                "train_accuracy": float(accuracy.detach()),
            })
    with torch.no_grad():
        features, target = task_batch(
            task, args.test_batch_size, args.sequence_length, test_generator, device
        )
        logit, state = model(features)
        loss = F.binary_cross_entropy_with_logits(logit, target)
        accuracy = ((logit >= 0.0) == target.bool()).float().mean()
        state_binary = bool(torch.all((state == -1.0) | (state == 1.0)).item())
        weights_binary = all(bool(torch.all(
            (binary(parameter) == -1.0) | (binary(parameter) == 1.0)
        ).item()) for name, parameter in model.named_parameters() if "weight" in name)
        finite = all(bool(torch.isfinite(parameter).all().item()) for parameter in model.parameters())
    return {
        "task": task,
        "test_accuracy": float(accuracy),
        "test_loss_bits": float(loss / math.log(2.0)),
        "binary_hidden": state_binary,
        "binary_forward_weights": weights_binary,
        "finite_parameters": finite,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "curve": curve,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--test-batch-size", type=int, default=8192)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("preregistered gate requires CUDA")
    started = time.perf_counter()
    tasks = {}
    for index, task in enumerate(TASKS):
        print(f"[BIT-TAPE] train {task}", flush=True)
        tasks[task] = train_task(task, args, device, SEED + 100 * index)
        print(
            f"[{task}] accuracy={tasks[task]['test_accuracy']:.6f} "
            f"bits={tasks[task]['test_loss_bits']:.6f}", flush=True,
        )
    gates = {
        "all_task_accuracy_ge_0_98": all(
            row["test_accuracy"] >= 0.98 for row in tasks.values()
        ),
        "all_hidden_binary": all(row["binary_hidden"] for row in tasks.values()),
        "all_forward_weights_binary": all(
            row["binary_forward_weights"] for row in tasks.values()
        ),
        "all_finite": all(row["finite_parameters"] for row in tasks.values()),
    }
    verdict = (
        "PASS_BIT_TAPE_ROUTER_BUILD_NATURAL_GLIM_MODEL"
        if all(gates.values()) else "KILL_BIT_TAPE_BOOLEAN_ROUTER"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {"output": str(args.output), "lags": LAGS},
        "algorithm": {
            "memory": "lossless 128-bit tape",
            "relations": "dyadic XOR tapes",
            "router": "two binary XNOR-threshold layers",
            "training": "binary forward shadow-weight STE",
        },
        "device": {
            "name": torch.cuda.get_device_name(device),
            "torch": torch.__version__, "cuda": torch.version.cuda,
        },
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
