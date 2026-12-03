#!/usr/bin/env python3
"""One sealed matched PLSB-vs-RWKV synthetic performance comparison."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM4_02_PHASE_LOCKED_SPIKE_BRAIN_LOCAL as plsb


ROOT = Path(__file__).resolve().parent
CONTRACT = ROOT / "GLIM4_02_PLSB_VS_RWKV_MATCHED_CONTRACT_2026-08-26.md"
DEFAULT_PARENT_RESULT = ROOT / "GLIM4_02_PLSB_SYNTHETIC_RESULT_2026-08-26.json"
DEFAULT_PARENT_ARTIFACT = ROOT / "GLIM4_02_PLSB_SYNTHETIC_2026-08-26.pt"
EXPECTED_PARENT_ARTIFACT_SHA256 = "c69ee536a19fb1e9cdb48153e7ae5cbb61105816560f8ac9ec2e361e927f681a"
SCHEMA = "GLIM4_02_PLSB_VS_RWKV_MATCHED_V1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


class RWKVChoiceBody(nn.Module):
    """GLIM2-style RWKV time-mix under PLSB's query-before-observe event contract."""

    def __init__(self, base_bias: np.ndarray, hidden_size: int = 44) -> None:
        super().__init__()
        if len(base_bias) != plsb.CHOICES:
            raise ValueError("unexpected choice-state count")
        self.hidden_size = hidden_size
        self.activity_name = "receptance_rate"
        self.event_synapse = nn.Parameter(torch.empty(plsb.CHOICES * 2, hidden_size))
        self.boundary_synapse = nn.Parameter(torch.empty(hidden_size))
        self.mu_r = nn.Parameter(torch.full((hidden_size,), 0.5))
        self.mu_k = nn.Parameter(torch.full((hidden_size,), 0.5))
        self.mu_v = nn.Parameter(torch.full((hidden_size,), 0.5))
        self.W_r = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_v = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_o = nn.Linear(hidden_size, hidden_size, bias=False)
        self.w = nn.Parameter(torch.empty(hidden_size))
        self.read_synapse = nn.Parameter(torch.empty(plsb.CHOICES, hidden_size))
        self.delta_bias = nn.Parameter(torch.zeros(plsb.CHOICES))
        self.register_buffer("base_bias", torch.from_numpy(base_bias.astype(np.float32)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.event_synapse, mean=0.20, std=0.22)
        nn.init.normal_(self.boundary_synapse, mean=0.0, std=0.08)
        for layer in (self.W_r, self.W_k, self.W_v, self.W_o):
            nn.init.orthogonal_(layer.weight)
            with torch.no_grad():
                layer.weight.mul_(0.50)
        nn.init.normal_(self.read_synapse, mean=0.0, std=0.03)
        nn.init.zeros_(self.delta_bias)
        with torch.no_grad():
            rank = torch.arange(self.hidden_size, dtype=self.w.dtype, device=self.w.device)
            rank = rank / max(1, self.hidden_size - 1)
            half_life = 0.3 * (256.0 / 0.3) ** (rank.square())
            self.w.copy_(-math.log(2.0) / half_life)

    def forward(
        self,
        q: torch.Tensor,
        bit: torch.Tensor,
        boundary: torch.Tensor,
        valid: torch.Tensor,
        reset_before: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        event = q * 2 + bit.long()
        x = self.event_synapse[event] + boundary.unsqueeze(2) * self.boundary_synapse
        x = x * valid.unsqueeze(2)
        previous = torch.zeros_like(x)
        previous[:, 1:] = x[:, :-1]
        if reset_before is not None:
            previous = previous * (~reset_before).unsqueeze(2)

        mu_r = torch.sigmoid(self.mu_r)
        mu_k = torch.sigmoid(self.mu_k)
        mu_v = torch.sigmoid(self.mu_v)
        receptance = torch.sigmoid(self.W_r(mu_r * x + (1.0 - mu_r) * previous))
        key = self.W_k(mu_k * x + (1.0 - mu_k) * previous)
        value = self.W_v(mu_v * x + (1.0 - mu_v) * previous)

        decay = torch.exp(torch.clamp(self.w, max=-0.001)).unsqueeze(0)
        weighted_key = torch.exp(torch.clamp(self.w.view(1, 1, -1) + key, max=20.0))
        numerator = torch.zeros(q.shape[0], self.hidden_size, device=q.device, dtype=x.dtype)
        denominator = torch.zeros_like(numerator)
        mixed_values: list[torch.Tensor] = []
        state_abs_max = torch.zeros((), device=q.device, dtype=x.dtype)
        for step in range(q.shape[1]):
            if reset_before is not None:
                keep = (~reset_before[:, step]).to(x.dtype).unsqueeze(1)
                numerator = numerator * keep
                denominator = denominator * keep
            wk = weighted_key[:, step]
            out = (numerator + wk * value[:, step]) / (denominator + wk + 1.0e-8)
            mixed_values.append(out)
            updated_numerator = decay * numerator + wk * value[:, step]
            updated_denominator = decay * denominator + wk
            use = valid[:, step].to(x.dtype).unsqueeze(1)
            numerator = updated_numerator * use + numerator * (1.0 - use)
            denominator = updated_denominator * use + denominator * (1.0 - use)
            state_abs_max = torch.maximum(
                state_abs_max,
                torch.maximum(torch.max(torch.abs(numerator)), torch.max(torch.abs(denominator))),
            )
        mixed = torch.stack(mixed_values, dim=1)
        emitted = self.W_o(receptance * mixed) * valid.unsqueeze(2)
        read_before = torch.zeros_like(emitted)
        read_before[:, 1:] = emitted[:, :-1]
        if reset_before is not None:
            read_before = read_before * (~reset_before).unsqueeze(2)
        logits = (
            self.base_bias[q]
            + self.delta_bias[q]
            + torch.sum(self.read_synapse[q] * read_before, dim=2)
        )
        activity_sum = torch.sum(receptance * valid.unsqueeze(2))
        return logits, activity_sum, state_abs_max


def initial_identity(left: nn.Module, right: nn.Module) -> tuple[bool, float]:
    errors = [
        float(torch.max(torch.abs(left.state_dict()[key] - right.state_dict()[key])).item())
        for key in left.state_dict()
    ]
    maximum = max(errors, default=0.0)
    return maximum == 0.0, maximum


def rwkv_exact_audit(model: RWKVChoiceBody, dataset: plsb.EventDataset) -> dict[str, Any]:
    model = model.cpu().eval()
    one_index = np.asarray([0], dtype=np.int64)
    pair_index = np.asarray([0, min(1, len(dataset.q) - 1)], dtype=np.int64)
    one = plsb.to_device(dataset, one_index, torch.device("cpu"))
    pair = plsb.to_device(dataset, pair_index, torch.device("cpu"))
    mutated_bit = one["bit"].clone()
    mutation_step = min(10, int(one["valid"][0].sum().item()) - 2)
    mutated_bit[0, mutation_step] = 1.0 - mutated_bit[0, mutation_step]
    with torch.no_grad():
        original, activity, maximum = model(one["q"], one["bit"], one["boundary"], one["valid"])
        mutated, _, _ = model(one["q"], mutated_bit, one["boundary"], one["valid"])
        batched, _, _ = model(pair["q"], pair["bit"], pair["boundary"], pair["valid"])
    valid_length = int(one["valid"][0].sum().item())
    return {
        "mutation_step": mutation_step,
        "query_before_observe_current_logit_max_error": float(
            torch.max(torch.abs(original[0, mutation_step] - mutated[0, mutation_step])).item()
        ),
        "observed_bit_changes_next_logit_abs": float(
            torch.abs(original[0, mutation_step + 1] - mutated[0, mutation_step + 1]).item()
        ),
        "single_vs_batch_logit_max_error": float(
            torch.max(torch.abs(original[0, :valid_length] - batched[0, :valid_length])).item()
        ),
        "finite": bool(
            torch.isfinite(original).all().item()
            and torch.isfinite(activity).item()
            and torch.isfinite(maximum).item()
        ),
    }


def train_body(
    model: nn.Module,
    dataset: plsb.EventDataset,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> dict[str, Any]:
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1.0e-4)
    curve: list[dict[str, float | int]] = []
    steps = 0
    started = time.perf_counter()
    for epoch in range(epochs):
        order = np.random.default_rng(plsb.SEED + epoch * 101).permutation(len(dataset.q))
        loss_sum = 0.0
        bit_count = 0
        for left in range(0, len(order), batch_size):
            indices = order[left : left + batch_size]
            batch = plsb.to_device(dataset, indices, device)
            optimizer.zero_grad(set_to_none=True)
            logits, _, _ = model(batch["q"], batch["bit"], batch["boundary"], batch["valid"])
            selected_logits = logits[batch["score"]]
            selected_bits = batch["bit"][batch["score"]]
            loss = F.binary_cross_entropy_with_logits(selected_logits, selected_bits)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            count = int(selected_bits.numel())
            loss_sum += float(loss.item()) * count
            bit_count += count
            steps += 1
        if epoch == 0 or epoch + 1 == epochs or (epoch + 1) % 10 == 0:
            row = {"epoch": epoch + 1, "target_bit_nats": loss_sum / bit_count}
            curve.append(row)
            print(f"[RWKV-TRAIN] epoch={epoch + 1}/{epochs} nats={row['target_bit_nats']:.6f}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {"optimizer_steps": steps, "elapsed_seconds": time.perf_counter() - started, "curve": curve}


def evaluate_body(
    model: nn.Module,
    dataset: plsb.EventDataset,
    device: torch.device,
    batch_size: int,
    reset_at_target: bool,
) -> dict[str, Any]:
    model.to(device).eval()
    loss_sum = 0.0
    correct = target_bits = valid_events = 0
    activity_sum = 0.0
    state_abs_max = 0.0
    finite = True
    with torch.no_grad():
        for left in range(0, len(dataset.q), batch_size):
            indices = np.arange(left, min(left + batch_size, len(dataset.q)), dtype=np.int64)
            batch = plsb.to_device(dataset, indices, device)
            reset = batch["reset_before"] if reset_at_target else None
            logits, activity, maximum = model(
                batch["q"], batch["bit"], batch["boundary"], batch["valid"], reset
            )
            selected_logits = logits[batch["score"]]
            selected_bits = batch["bit"][batch["score"]]
            loss_sum += float(
                F.binary_cross_entropy_with_logits(selected_logits, selected_bits, reduction="sum").item()
            )
            correct += int(((selected_logits >= 0.0) == (selected_bits >= 0.5)).sum().item())
            target_bits += int(selected_bits.numel())
            valid_events += int(batch["valid"].sum().item())
            activity_sum += float(activity.item())
            state_abs_max = max(state_abs_max, float(maximum.item()))
            finite = finite and bool(torch.isfinite(logits).all().item())
    activity_name = getattr(model, "activity_name", "firing_rate")
    return {
        "target_bpc": loss_sum / (len(dataset.q) * math.log(2.0)),
        "target_bit_cross_entropy": loss_sum / (target_bits * math.log(2.0)),
        "target_bit_accuracy": correct / target_bits,
        activity_name: activity_sum / (valid_events * model.hidden_size),
        "state_abs_max": state_abs_max,
        "finite": finite and math.isfinite(loss_sum) and math.isfinite(state_abs_max),
    }


def inference_benchmark(
    model: nn.Module,
    dataset: plsb.EventDataset,
    device: torch.device,
    repeats: int,
) -> dict[str, Any]:
    model.to(device).eval()
    batch = plsb.to_device(dataset, np.arange(len(dataset.q), dtype=np.int64), device)

    def run() -> None:
        with torch.no_grad():
            model(batch["q"], batch["bit"], batch["boundary"], batch["valid"])

    for _ in range(3):
        run()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for _ in range(repeats):
        run()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = int(torch.cuda.max_memory_allocated(device))
    else:
        peak = 0
    elapsed = time.perf_counter() - started
    choices = int(dataset.valid.sum()) * repeats
    return {
        "repeats": repeats,
        "mean_seconds": elapsed / repeats,
        "choices_per_second": choices / elapsed,
        "cuda_peak_allocated_bytes": peak,
    }


def backward_benchmark(
    model: nn.Module,
    dataset: plsb.EventDataset,
    device: torch.device,
    batch_size: int,
    repeats: int,
) -> dict[str, Any]:
    probe = copy.deepcopy(model).to(device).train()
    batch = plsb.to_device(dataset, np.arange(min(batch_size, len(dataset.q)), dtype=np.int64), device)

    def run() -> None:
        probe.zero_grad(set_to_none=True)
        logits, _, _ = probe(batch["q"], batch["bit"], batch["boundary"], batch["valid"])
        loss = F.binary_cross_entropy_with_logits(logits[batch["score"]], batch["bit"][batch["score"]])
        loss.backward()

    for _ in range(2):
        run()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for _ in range(repeats):
        run()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = int(torch.cuda.max_memory_allocated(device))
    else:
        peak = 0
    elapsed = time.perf_counter() - started
    return {
        "repeats": repeats,
        "mean_seconds": elapsed / repeats,
        "cuda_peak_allocated_bytes": peak,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("AUDIT", "RUN"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--parent-result", type=Path, default=DEFAULT_PARENT_RESULT)
    parser.add_argument("--parent-artifact", type=Path, default=DEFAULT_PARENT_ARTIFACT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rwkv-hidden-size", type=int, default=44)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2.0e-3)
    parser.add_argument("--benchmark-repeats", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() or (args.checkpoint is not None and args.checkpoint.exists()):
        raise FileExistsError("refusing to overwrite output or checkpoint")
    if args.mode == "RUN" and args.checkpoint is None:
        raise ValueError("--checkpoint is required in RUN mode")
    started = time.perf_counter()
    parent_result = json.loads(args.parent_result.read_text(encoding="utf-8"))
    parent_artifact_sha = sha256_file(args.parent_artifact)
    program = plsb.ceps.compile_program()
    shuffle_mapping, shuffle_audit = plsb.matched_derangement(program, plsb.SEED + 1)
    true_mapping = np.arange(plsb.LEGAL_WORDS, dtype=np.int32)
    train_semantic = plsb.semantic_samples(8, 5, heldout=False)
    test_semantic = plsb.semantic_samples(8, 5, heldout=True)
    train_true = plsb.encode_samples(train_semantic, true_mapping, program)
    test_true = plsb.encode_samples(test_semantic, true_mapping, program)
    train_shuffle = plsb.encode_samples(train_semantic, shuffle_mapping, program)
    test_shuffle = plsb.encode_samples(test_semantic, shuffle_mapping, program)

    torch.manual_seed(plsb.SEED)
    snn_preview = plsb.PhaseLockedSpikeBrain(program.base_bias, 64)
    torch.manual_seed(plsb.SEED)
    rwkv_true = RWKVChoiceBody(program.base_bias, args.rwkv_hidden_size)
    torch.manual_seed(plsb.SEED)
    rwkv_shuffle = RWKVChoiceBody(program.base_bias, args.rwkv_hidden_size)
    identical, identity_error = initial_identity(rwkv_true, rwkv_shuffle)
    rwkv_audit = rwkv_exact_audit(rwkv_true, test_true)
    snn_parameters = parameter_count(snn_preview)
    rwkv_parameters = parameter_count(rwkv_true)
    parameter_ratio = rwkv_parameters / snn_parameters

    regenerated = {
        "true_train_q_sha256": plsb.sha256_array(train_true.q),
        "shuffle_train_q_sha256": plsb.sha256_array(train_shuffle.q),
        "true_test_q_sha256": plsb.sha256_array(test_true.q),
        "shuffle_test_q_sha256": plsb.sha256_array(test_shuffle.q),
    }
    provenance_match = all(
        regenerated[key] == parent_result["provenance"][key] for key in regenerated
    )
    exact_gates = {
        "parent_exact_gates_all_pass": all(parent_result["exact_gates"].values()),
        "parent_performance_gates_all_pass": all(parent_result["performance_gates"].values()),
        "parent_verdict_pass": parent_result["verdict"].startswith("GLIM4_02_SYNTHETIC_CAPACITY_GATE_PASS"),
        "parent_artifact_sha256_exact": parent_artifact_sha == EXPECTED_PARENT_ARTIFACT_SHA256,
        "regenerated_data_sha256_exact": provenance_match,
        "shuffle_mapping_sha256_exact": shuffle_audit["mapping_sha256"] == parent_result["shuffle_audit"]["mapping_sha256"],
        "parameter_ratio_within_2pct": 0.98 <= parameter_ratio <= 1.02,
        "rwkv_arm_step0_identity": identical,
        "rwkv_query_before_observe_exact": rwkv_audit["query_before_observe_current_logit_max_error"] == 0.0,
        "rwkv_observed_bit_changes_next_logit": rwkv_audit["observed_bit_changes_next_logit_abs"] > 0.0,
        "rwkv_single_batch_error_le_1e_6": rwkv_audit["single_vs_batch_logit_max_error"] <= 1.0e-6,
        "rwkv_initial_forward_finite": rwkv_audit["finite"],
    }
    common: dict[str, Any] = {
        "schema": SCHEMA,
        "mode": args.mode,
        "configuration": {
            "snn_hidden_size": 64,
            "rwkv_hidden_size": args.rwkv_hidden_size,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "training_samples": len(train_semantic),
            "heldout_samples": len(test_semantic),
            "median_delay_choices": float(np.median(test_true.delay_choices)),
        },
        "parameters": {
            "snn": snn_parameters,
            "rwkv": rwkv_parameters,
            "rwkv_over_snn": parameter_ratio,
        },
        "rwkv_audit": rwkv_audit,
        "rwkv_step0_identity_max_error": identity_error,
        "regenerated_provenance": regenerated,
        "exact_gates": exact_gates,
        "provenance": {
            "code_sha256": sha256_file(Path(__file__)),
            "contract_sha256": sha256_file(CONTRACT),
            "parent_result_sha256": sha256_file(args.parent_result),
            "parent_artifact_sha256": parent_artifact_sha,
            "parent_code_sha256": sha256_file(ROOT / "GLIM4_02_PHASE_LOCKED_SPIKE_BRAIN_LOCAL.py"),
        },
    }
    if not all(exact_gates.values()):
        common.update({
            "verdict": "GLIM4_02_PLSB_VS_RWKV_BLOCK_RUN_EXACT_GATE_FAIL",
            "elapsed_seconds": time.perf_counter() - started,
        })
        save_json_once(args.output, common)
        print(json.dumps(common, ensure_ascii=False, indent=2), flush=True)
        return
    if args.mode == "AUDIT":
        common.update({
            "verdict": "GLIM4_02_PLSB_VS_RWKV_EXACT_GATE_PASS",
            "elapsed_seconds": time.perf_counter() - started,
        })
        save_json_once(args.output, common)
        print(json.dumps(common, ensure_ascii=False, indent=2), flush=True)
        return

    device = torch.device(args.device)
    artifact = torch.load(args.parent_artifact, map_location=device, weights_only=True)
    snn_true = plsb.PhaseLockedSpikeBrain(program.base_bias, 64).to(device)
    snn_shuffle = plsb.PhaseLockedSpikeBrain(program.base_bias, 64).to(device)
    snn_true.load_state_dict(artifact["true_state_dict"], strict=True)
    snn_shuffle.load_state_dict(artifact["shuffle_state_dict"], strict=True)

    snn_metrics = {
        "true_train": evaluate_body(snn_true, train_true, device, args.batch_size, False),
        "true_heldout": evaluate_body(snn_true, test_true, device, args.batch_size, False),
        "true_reset": evaluate_body(snn_true, test_true, device, args.batch_size, True),
        "shuffle_train": evaluate_body(snn_shuffle, train_shuffle, device, args.batch_size, False),
        "shuffle_heldout": evaluate_body(snn_shuffle, test_shuffle, device, args.batch_size, False),
    }
    parent_replay_error = abs(
        snn_metrics["true_heldout"]["target_bpc"]
        - parent_result["metrics"]["true_heldout"]["target_bpc"]
    )
    if parent_replay_error > 1.0e-9:
        raise RuntimeError(f"parent SNN replay mismatch: {parent_replay_error}")

    print(f"[MATCHED-RUN] device={device} snn_params={snn_parameters} rwkv_params={rwkv_parameters}", flush=True)
    rwkv_true_training = train_body(
        rwkv_true, train_true, device, args.epochs, args.batch_size, args.learning_rate
    )
    rwkv_shuffle_training = train_body(
        rwkv_shuffle, train_shuffle, device, args.epochs, args.batch_size, args.learning_rate
    )
    rwkv_metrics = {
        "true_train": evaluate_body(rwkv_true, train_true, device, args.batch_size, False),
        "true_heldout": evaluate_body(rwkv_true, test_true, device, args.batch_size, False),
        "true_reset": evaluate_body(rwkv_true, test_true, device, args.batch_size, True),
        "shuffle_train": evaluate_body(rwkv_shuffle, train_shuffle, device, args.batch_size, False),
        "shuffle_heldout": evaluate_body(rwkv_shuffle, test_shuffle, device, args.batch_size, False),
    }

    saved = {
        "schema": SCHEMA,
        "rwkv_true_state_dict": {key: value.detach().cpu() for key, value in rwkv_true.state_dict().items()},
        "rwkv_shuffle_state_dict": {key: value.detach().cpu() for key, value in rwkv_shuffle.state_dict().items()},
        "configuration": common["configuration"],
        "provenance": common["provenance"],
    }
    torch.save(saved, args.checkpoint)
    reloaded = torch.load(args.checkpoint, map_location=device, weights_only=True)
    reload_model = RWKVChoiceBody(program.base_bias, args.rwkv_hidden_size).to(device)
    reload_model.load_state_dict(reloaded["rwkv_true_state_dict"], strict=True)
    reload_metrics = evaluate_body(reload_model, test_true, device, args.batch_size, False)
    reload_error = abs(reload_metrics["target_bpc"] - rwkv_metrics["true_heldout"]["target_bpc"])

    benchmark = {
        "snn_inference": inference_benchmark(snn_true, test_true, device, args.benchmark_repeats),
        "rwkv_inference": inference_benchmark(rwkv_true, test_true, device, args.benchmark_repeats),
        "snn_forward_backward": backward_benchmark(snn_true, train_true, device, args.batch_size, 10),
        "rwkv_forward_backward": backward_benchmark(rwkv_true, train_true, device, args.batch_size, 10),
    }
    bpc_advantage = rwkv_metrics["true_heldout"]["target_bpc"] - snn_metrics["true_heldout"]["target_bpc"]
    accuracy_advantage = (
        snn_metrics["true_heldout"]["target_bit_accuracy"]
        - rwkv_metrics["true_heldout"]["target_bit_accuracy"]
    )
    ownership = {
        "snn_shuffle_minus_true_bpc": snn_metrics["shuffle_heldout"]["target_bpc"] - snn_metrics["true_heldout"]["target_bpc"],
        "rwkv_shuffle_minus_true_bpc": rwkv_metrics["shuffle_heldout"]["target_bpc"] - rwkv_metrics["true_heldout"]["target_bpc"],
        "snn_reset_minus_true_bpc": snn_metrics["true_reset"]["target_bpc"] - snn_metrics["true_heldout"]["target_bpc"],
        "rwkv_reset_minus_true_bpc": rwkv_metrics["true_reset"]["target_bpc"] - rwkv_metrics["true_heldout"]["target_bpc"],
    }
    if bpc_advantage >= 0.10 and accuracy_advantage > 0.0:
        verdict = "GLIM4_02_PLSB_ACCURACY_WIN_ON_SYNTHETIC__NOT_NATURAL_LANGUAGE"
    elif bpc_advantage <= -0.10 and accuracy_advantage < 0.0:
        verdict = "GLIM4_02_RWKV_ACCURACY_WIN_ON_SYNTHETIC"
    else:
        verdict = "GLIM4_02_PLSB_VS_RWKV_MIXED_OR_TIE"
    run_gates = {
        "snn_parent_replay_error_le_1e_9": parent_replay_error <= 1.0e-9,
        "rwkv_optimizer_steps_match_parent": (
            rwkv_true_training["optimizer_steps"]
            == rwkv_shuffle_training["optimizer_steps"]
            == parent_result["training"]["true"]["optimizer_steps"]
        ),
        "all_metrics_finite": all(
            metrics["finite"] for metrics in (*snn_metrics.values(), *rwkv_metrics.values())
        ),
        "rwkv_strict_reload_error_le_1e_9": reload_error <= 1.0e-9,
    }
    if not all(run_gates.values()):
        verdict = "GLIM4_02_PLSB_VS_RWKV_RUN_INVALID"
    common.update({
        "verdict": verdict,
        "snn_metrics": snn_metrics,
        "rwkv_metrics": rwkv_metrics,
        "comparison": {
            "rwkv_minus_snn_true_heldout_bpc": bpc_advantage,
            "snn_minus_rwkv_true_heldout_accuracy": accuracy_advantage,
            "ownership": ownership,
        },
        "training": {
            "rwkv_true": rwkv_true_training,
            "rwkv_shuffle": rwkv_shuffle_training,
        },
        "benchmark": benchmark,
        "run_gates": run_gates,
        "artifact": {
            "path": str(args.checkpoint.resolve()),
            "sha256": sha256_file(args.checkpoint),
            "strict_reload_target_bpc_abs_error": reload_error,
        },
        "parent_snn_replay_target_bpc_abs_error": parent_replay_error,
        "elapsed_seconds": time.perf_counter() - started,
    })
    save_json_once(args.output, common)
    print(json.dumps(common, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
