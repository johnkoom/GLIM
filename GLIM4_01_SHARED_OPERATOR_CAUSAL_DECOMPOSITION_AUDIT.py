#!/usr/bin/env python3
"""Causal decomposition of the failed Shared Operator COPY32 gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM4_01_SHARED_OPERATOR_FLOW_LOCAL as source


ROOT = Path(__file__).resolve().parent
DESIGN = ROOT / "GLIM4_01_SHARED_OPERATOR_CAUSAL_DECOMPOSITION_사전설계.md"
PARENT_RESULT = ROOT / "GLIM4_01_SHARED_OPERATOR_FLOW_SYNTHETIC_GATE.json"
OUTPUT = ROOT / "GLIM4_01_SHARED_OPERATOR_CAUSAL_DECOMPOSITION.json"

COPY_LAG = 32
TAPE_WIDTH = COPY_LAG + 1
STATE = source.STATE
RANK = source.RANK
SEQUENCE = source.SYNTHETIC_SEQUENCE
BATCH = source.SYNTHETIC_BATCH
STEPS = source.SYNTHETIC_STEPS
LEARNING_RATE = source.LEARNING_RATE
SEED = source.SEED
PROBE_LAGS = tuple(range(1, 65))
INFLUENCE_LAGS = (1, 2, 4, 8, 16, 24, 32, 40, 48, 64)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def make_copy_batch(
    batch: int,
    length: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bits = torch.randint(0, 2, (batch, length), generator=generator, device=device)
    target = torch.zeros_like(bits)
    mask = torch.zeros_like(bits, dtype=torch.bool)
    target[:, COPY_LAG:] = bits[:, :-COPY_LAG]
    mask[:, COPY_LAG:] = True
    return bits, target, mask


def tape_features(bits: torch.Tensor) -> torch.Tensor:
    signed = bits.float().mul(2.0).sub(1.0)
    padded = F.pad(signed, (COPY_LAG, 0))
    chronological = padded.unfold(1, TAPE_WIDTH, 1)
    return chronological.flip(-1)


class TapeReadout(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(TAPE_WIDTH))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, bits: torch.Tensor) -> torch.Tensor:
        return tape_features(bits) @ self.weight + self.bias


def exact_tape_audit(device: torch.device) -> dict[str, Any]:
    generator = torch.Generator(device=device).manual_seed(SEED + 200_000)
    bits, target, mask = make_copy_batch(4_096, 256, generator, device)
    features = tape_features(bits)
    exact_logits = features[..., COPY_LAG] * 32.0
    exact_accuracy = float(((exact_logits[mask] >= 0) == target[mask].bool()).float().mean())

    torch.manual_seed(SEED + 210_000)
    learner = TapeReadout().to(device)
    optimizer = torch.optim.AdamW(
        learner.parameters(), lr=LEARNING_RATE, weight_decay=0.01,
    )
    train_generator = torch.Generator(device=device).manual_seed(SEED + 220_000)
    curve: list[dict[str, float]] = []
    started = time.perf_counter()
    for step in range(1, STEPS + 1):
        train_bits, train_target, train_mask = make_copy_batch(
            BATCH, SEQUENCE, train_generator, device,
        )
        optimizer.zero_grad(set_to_none=True)
        logits = learner(train_bits)
        loss = F.binary_cross_entropy_with_logits(
            logits[train_mask], train_target[train_mask].float(),
        )
        loss.backward()
        optimizer.step()
        if step == 1 or step % 200 == 0 or step == STEPS:
            accuracy = ((logits[train_mask] >= 0) == train_target[train_mask].bool()).float().mean()
            curve.append({
                "step": step,
                "loss_bits": float(loss.detach() / math.log(2.0)),
                "fresh_training_batch_accuracy": float(accuracy),
            })

    with torch.no_grad():
        test_bits, test_target, test_mask = make_copy_batch(
            4_096, 256, train_generator, device,
        )
        test_logits = learner(test_bits)
        test_loss = F.binary_cross_entropy_with_logits(
            test_logits[test_mask], test_target[test_mask].float(),
        )
        test_accuracy = ((test_logits[test_mask] >= 0) == test_target[test_mask].bool()).float().mean()
    return {
        "exact_read_accuracy": exact_accuracy,
        "learned_read_test_accuracy": float(test_accuracy),
        "learned_read_test_loss_bits": float(test_loss / math.log(2.0)),
        "learned_weight": [float(value) for value in learner.weight.detach().cpu()],
        "learned_bias": float(learner.bias.detach().cpu()),
        "curve": curve,
        "elapsed_seconds": time.perf_counter() - started,
    }


def train_shared_operator(device: torch.device) -> tuple[source.SharedOperatorFlow, dict[str, Any]]:
    torch.manual_seed(SEED)
    generator = torch.Generator(device=device).manual_seed(SEED + 10_000)
    model = source.SharedOperatorFlow(phases=1).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.01,
    )
    phases = torch.zeros((BATCH, SEQUENCE), dtype=torch.long, device=device)
    curve: list[dict[str, float]] = []
    started = time.perf_counter()
    for step in range(1, STEPS + 1):
        bits, target, mask = make_copy_batch(BATCH, SEQUENCE, generator, device)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(bits, phases, phases)
        loss = F.binary_cross_entropy_with_logits(logits[mask], target[mask].float())
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 200 == 0 or step == STEPS:
            accuracy = ((logits[mask] >= 0) == target[mask].bool()).float().mean()
            curve.append({
                "step": step,
                "loss_bits": float(loss.detach() / math.log(2.0)),
                "fresh_training_batch_accuracy": float(accuracy),
                "gradient_norm": float(gradient_norm),
            })

    with torch.no_grad():
        test_bits, test_target, test_mask = make_copy_batch(1_024, 256, generator, device)
        test_phases = torch.zeros_like(test_bits)
        test_logits, _ = model(test_bits, test_phases, test_phases)
        test_loss = F.binary_cross_entropy_with_logits(
            test_logits[test_mask], test_target[test_mask].float(),
        )
        test_accuracy = ((test_logits[test_mask] >= 0) == test_target[test_mask].bool()).float().mean()
    result = {
        "test_accuracy": float(test_accuracy),
        "test_loss_bits": float(test_loss / math.log(2.0)),
        "curve": curve,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "finite": bool(
            torch.isfinite(test_loss)
            and all(torch.isfinite(parameter).all() for parameter in model.parameters())
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return model, result


@torch.no_grad()
def state_sequence(model: source.SharedOperatorFlow, bits: torch.Tensor) -> torch.Tensor:
    phases = torch.zeros_like(bits)
    state: torch.Tensor | None = None
    states: list[torch.Tensor] = []
    for position in range(bits.shape[1]):
        _, state = model(
            bits[:, position:position + 1],
            phases[:, position:position + 1],
            phases[:, position:position + 1],
            state,
        )
        states.append(state)
    return torch.stack(states, dim=1)


@torch.no_grad()
def frozen_linear_probe(
    model: source.SharedOperatorFlow,
    device: torch.device,
) -> dict[str, Any]:
    generator = torch.Generator(device=device).manual_seed(SEED + 300_000)
    train_bits = torch.randint(0, 2, (1_024, 128), generator=generator, device=device)
    test_bits = torch.randint(0, 2, (1_024, 160), generator=generator, device=device)
    train_states = state_sequence(model, train_bits)[:, 64:, :]
    test_states = state_sequence(model, test_bits)[:, 64:, :]

    train_x = train_states.reshape(-1, STATE)
    test_x = test_states.reshape(-1, STATE)
    train_x = torch.cat((train_x, torch.ones((train_x.shape[0], 1), device=device)), dim=1)
    test_x = torch.cat((test_x, torch.ones((test_x.shape[0], 1), device=device)), dim=1)

    train_targets = torch.stack(
        [train_bits[:, 64 - lag:128 - lag] for lag in PROBE_LAGS], dim=-1,
    ).reshape(-1, len(PROBE_LAGS)).float().mul(2.0).sub(1.0)
    test_targets = torch.stack(
        [test_bits[:, 64 - lag:160 - lag] for lag in PROBE_LAGS], dim=-1,
    ).reshape(-1, len(PROBE_LAGS)).float().mul(2.0).sub(1.0)

    ridge = 1.0e-2
    gram = train_x.T @ train_x
    gram.diagonal().add_(ridge)
    weights = torch.linalg.solve(gram, train_x.T @ train_targets)
    predictions = test_x @ weights
    accuracy = ((predictions >= 0) == (test_targets >= 0)).float().mean(dim=0)
    return {
        "method": "frozen-state ridge linear probe with bias",
        "ridge": ridge,
        "train_samples": train_x.shape[0],
        "test_samples": test_x.shape[0],
        "accuracy_by_lag": {
            str(lag): float(accuracy[index]) for index, lag in enumerate(PROBE_LAGS)
        },
        "selected_accuracy": {
            str(lag): float(accuracy[lag - 1]) for lag in INFLUENCE_LAGS
        },
        "lag32_accuracy": float(accuracy[COPY_LAG - 1]),
    }


@torch.no_grad()
def counterfactual_influence(
    model: source.SharedOperatorFlow,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    generator = torch.Generator(device=device).manual_seed(SEED + 400_000)
    bits = torch.randint(0, 2, (512, SEQUENCE), generator=generator, device=device)
    phases = torch.zeros_like(bits)
    base_logits, base_state = model(bits, phases, phases)
    target_position = SEQUENCE - 1
    rows: dict[str, dict[str, float]] = {}
    for lag in INFLUENCE_LAGS:
        changed = bits.clone()
        changed[:, target_position - lag] ^= 1
        changed_logits, changed_state = model(changed, phases, phases)
        state_rms = (changed_state - base_state).square().mean(dim=-1).sqrt().mean()
        logit_delta = (changed_logits[:, target_position] - base_logits[:, target_position]).abs().mean()
        rows[str(lag)] = {
            "mean_state_rms_delta": float(state_rms),
            "mean_absolute_logit_delta": float(logit_delta),
        }
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    started = time.perf_counter()
    tape = exact_tape_audit(device)
    model, shared = train_shared_operator(device)
    probe = frozen_linear_probe(model, device)
    influence = counterfactual_influence(model, device)

    parent = json.loads(PARENT_RESULT.read_text(encoding="utf-8"))
    parent_final = float(parent["copy32_observed_curve"][-1]["fresh_training_batch_accuracy"])
    reproduced_final = float(shared["curve"][-1]["fresh_training_batch_accuracy"])
    gates = {
        "exact_tape_exact_read_eq_1": tape["exact_read_accuracy"] == 1.0,
        "exact_tape_learned_read_ge_0_98": tape["learned_read_test_accuracy"] >= 0.98,
        "shared_operator_failure_reproduced": shared["test_accuracy"] < 0.98,
        "step1200_matches_parent_within_0_03": abs(reproduced_final - parent_final) <= 0.03,
        "lag32_probe_ge_0_98": probe["lag32_accuracy"] >= 0.98,
        "all_finite": bool(
            shared["finite"]
            and math.isfinite(tape["learned_read_test_loss_bits"])
            and all(
                math.isfinite(value)
                for row in influence.values()
                for value in row.values()
            )
        ),
    }
    diagnostic_valid = bool(
        gates["exact_tape_exact_read_eq_1"]
        and gates["exact_tape_learned_read_ge_0_98"]
        and gates["shared_operator_failure_reproduced"]
        and gates["step1200_matches_parent_within_0_03"]
        and gates["all_finite"]
    )
    if not diagnostic_valid:
        verdict = "INVALID_CAUSAL_DIAGNOSTIC"
    elif gates["lag32_probe_ge_0_98"]:
        verdict = "CONFIRM_JOINT_READOUT_OPTIMIZATION_FAILURE"
    else:
        verdict = "CONFIRM_STATE_TRANSPORT_FAILURE"

    result = {
        "schema": "GLIM4_01_SHARED_OPERATOR_CAUSAL_DECOMPOSITION_V1",
        "verdict": verdict,
        "root_cause_hypothesis": (
            "COPY32 fails because the shared continuous state does not preserve a linearly "
            "addressable input bit across 32 subsequent transitions; the readout itself is "
            "not the primary bottleneck."
        ),
        "configuration": {
            "copy_lag": COPY_LAG,
            "tape_width": TAPE_WIDTH,
            "shared_state": STATE,
            "shared_rank": RANK,
            "sequence": SEQUENCE,
            "batch": BATCH,
            "steps": STEPS,
            "learning_rate": LEARNING_RATE,
        },
        "exact_tape": tape,
        "shared_operator": shared,
        "frozen_state_probe": probe,
        "counterfactual_influence": influence,
        "parent_step1200_fresh_training_accuracy": parent_final,
        "reproduced_step1200_fresh_training_accuracy": reproduced_final,
        "gates": gates,
        "diagnostic_valid": diagnostic_valid,
        "device": {
            "requested": str(device),
            "name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "provenance": {
            "code_sha256": sha256_file(Path(__file__)),
            "design_sha256": sha256_file(DESIGN),
            "parent_code_sha256": sha256_file(ROOT / "GLIM4_01_SHARED_OPERATOR_FLOW_LOCAL.py"),
            "parent_result_sha256": sha256_file(PARENT_RESULT),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "verdict": verdict,
        "exact_tape_learned": tape["learned_read_test_accuracy"],
        "shared_test": shared["test_accuracy"],
        "lag32_probe": probe["lag32_accuracy"],
        "output": str(output),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
