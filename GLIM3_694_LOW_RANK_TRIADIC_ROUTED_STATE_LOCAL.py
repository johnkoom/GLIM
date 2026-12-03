#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-694 compute-matched low-rank Triadic Routed State Lattice."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import GLIM3_683_GTQIM_LOCAL as g683
import GLIM3_693_TRSL_LOCAL as g693
import GLIM3_687_GLIM_TENSOR_PROGRAM_RECURRENCE_LOCAL as common


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_694_LRTRSL_SCREEN_SEED694101.json"
EXPERIMENT = "GLIM3_694_LOW_RANK_TRIADIC_ROUTED_STATE_V1"
ALL_ARMS = ("TF", "GI", "TRUE", "TOKEN", "SHUFFLE")
SEED = 694_101


class LowRankTRSLMixer(nn.Module):
    def __init__(self, width: int, bank_width: int, basis: int, role_map: torch.Tensor) -> None:
        super().__init__()
        self.width = width
        self.bank_width = bank_width
        self.basis = basis
        self.register_buffer("role_map", role_map.detach().clone(), persistent=True)
        self.value = nn.Linear(width, 4 * bank_width, bias=False)
        self.component_query = nn.Linear(width, 19 + 21 + 28, bias=False)
        self.basis_query = nn.Linear(width, 4 * basis, bias=False)
        self.generic = g693.RoutedBank(1, basis)
        self.cho = g693.RoutedBank(19, basis)
        self.jung = g693.RoutedBank(21, basis)
        self.jong = g693.RoutedBank(28, basis)
        self.role_gate = nn.Parameter(torch.zeros(3))
        self.binder = nn.Linear(7 * bank_width, width, bias=False)

    def forward(self, value: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        writes = self.value(value).reshape(*value.shape[:-1], 4, self.bank_width)
        c_query, j_query, t_query = self.component_query(value).split((19, 21, 28), dim=-1)
        basis = self.basis_query(value).reshape(*value.shape[:-1], 4, self.basis)
        route = self.role_map[token_ids]
        one_route = torch.zeros_like(token_ids)
        one_query = torch.zeros(*token_ids.shape, 1, device=token_ids.device, dtype=value.dtype)
        generic = self.generic(writes[:, :, 0], one_route, one_query, basis[:, :, 0])
        cho = self.cho(writes[:, :, 1], route[..., 0], c_query, basis[:, :, 1])
        jung = self.jung(writes[:, :, 2], route[..., 1], j_query, basis[:, :, 2])
        jong = self.jong(writes[:, :, 3], route[..., 2], t_query, basis[:, :, 3])
        gates = torch.tanh(self.role_gate).to(value.dtype)
        cho, jung, jong = cho * gates[0], jung * gates[1], jong * gates[2]
        return self.binder(torch.cat(
            (generic, cho, jung, jong, cho * jung, jung * jong, jong * cho), dim=-1
        ))


class LowRankTRSLBlock(nn.Module):
    def __init__(
        self, width: int, bank_width: int, basis: int, expansion: int,
        role_map: torch.Tensor,
    ) -> None:
        super().__init__()
        self.norm1 = g683.RMSNorm(width)
        self.norm2 = g683.RMSNorm(width)
        self.mixer = LowRankTRSLMixer(width, bank_width, basis, role_map)
        self.ffn = g683.SwiGLU(width, expansion)

    def forward(self, value: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        value = value + self.mixer(self.norm1(value), token_ids)
        return value + self.ffn(self.norm2(value))


class LowRankTRSLLM(nn.Module):
    def __init__(
        self, vocab: int, seq_len: int, width: int, layers: int, basis: int,
        bank_width: int, expansion: int, role_map: torch.Tensor,
        checkpoint_blocks: bool,
    ) -> None:
        super().__init__()
        self.arm = "LRTRSL"
        self.checkpoint_blocks = checkpoint_blocks
        self.embedding = nn.Embedding(vocab, width)
        self.position = nn.Embedding(seq_len, width)
        self.blocks = nn.ModuleList([
            LowRankTRSLBlock(width, bank_width, basis, expansion, role_map)
            for _ in range(layers)
        ])
        self.norm = g683.RMSNorm(width)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        length = token_ids.shape[1]
        positions = torch.arange(length, device=token_ids.device)
        value = self.embedding(token_ids) + self.position(positions).unsqueeze(0)
        for block in self.blocks:
            value = checkpoint(block, value, token_ids, use_reentrant=False) if self.training and self.checkpoint_blocks else block(value, token_ids)
        return F.linear(self.norm(value), self.embedding.weight)


def build_model(arm: str, vocab: int, maps: dict[str, torch.Tensor], args: argparse.Namespace) -> nn.Module:
    if arm == "TF":
        return g683.LanguageModel(
            vocab, args.seq_len, args.hidden, args.layers, args.heads, args.tf_ff,
            "TF", None, args.basis, args.checkpoint_blocks,
        )
    return LowRankTRSLLM(
        vocab, args.seq_len, args.hidden, args.layers, args.basis, args.bank_width,
        args.lrtrsl_ff, maps[arm], args.checkpoint_blocks,
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA required unless --allow-cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    arms = tuple(value.strip().upper() for value in args.arms.split(",") if value.strip())
    if not arms or any(arm not in ALL_ARMS for arm in arms):
        raise ValueError(f"invalid arms: {arms}")
    train, val, chars, frequency = common.load_data(args.train_chars)
    maps, map_audit = g683.build_role_maps(chars, frequency)
    schedule = common.schedule(len(train), args.seq_len, args.batch_size, args.steps, args.seed)
    eval_starts = np.linspace(0, len(val) - args.seq_len - 1, args.eval_windows, dtype=np.int64)

    counts: dict[str, int] = {}
    states: dict[str, dict[str, torch.Tensor]] = {}
    for arm in arms:
        common.seed_all(args.seed)
        model = build_model(arm, len(chars), maps, args)
        counts[arm] = common.trainable_count(model)
        states[arm] = {name: value.detach().clone() for name, value in model.state_dict().items()}
    role_counts = {counts[arm] for arm in arms if arm != "TF"}
    if len(role_counts) > 1:
        raise RuntimeError(f"role parameter mismatch: {counts}")

    role_arms = [arm for arm in arms if arm != "TF"]
    step0_error = 0.0
    future_error = 0.0
    if role_arms:
        models = {}
        for arm in role_arms:
            common.seed_all(args.seed)
            models[arm] = build_model(arm, len(chars), maps, args).eval()
        probe = torch.arange(2 * args.seq_len, dtype=torch.long).reshape(2, args.seq_len) % len(chars)
        with torch.no_grad():
            outputs = {arm: model(probe) for arm, model in models.items()}
        anchor = outputs[role_arms[0]]
        step0_error = max(float((anchor - outputs[arm]).abs().max()) for arm in role_arms)
        changed = probe.clone()
        changed[:, args.seq_len // 2 :] = torch.flip(changed[:, args.seq_len // 2 :], dims=(1,))
        with torch.no_grad():
            original = models[role_arms[0]](probe)
            perturbed = models[role_arms[0]](changed)
        future_error = float((original[:, : args.seq_len // 2] - perturbed[:, : args.seq_len // 2]).abs().max())
        if step0_error != 0.0 or future_error > 2e-5:
            raise RuntimeError(f"identity/causal audit failed: {step0_error=} {future_error=}")

    results: dict[str, Any] = {}
    for arm in arms:
        common.seed_all(args.seed)
        model = build_model(arm, len(chars), maps, args)
        results[arm] = g683.train_arm(
            arm, model, states[arm], train, val, schedule, eval_starts,
            args, device, amp_dtype,
        )
    bpc = {arm: float(result["final_bpc"]) for arm, result in results.items()}
    gains = {}
    if "TRUE" in bpc:
        gains = {f"{arm}_minus_TRUE": score - bpc["TRUE"] for arm, score in bpc.items() if arm != "TRUE"}
    parameter_delta = None
    time_ratio = None
    if "TF" in counts and "TRUE" in counts:
        parameter_delta = (counts["TRUE"] - counts["TF"]) / counts["TF"]
        time_ratio = results["TRUE"]["elapsed_seconds"] / results["TF"]["elapsed_seconds"]
    gates = {
        "finite": all(result["finite"] for result in results.values()),
        "step0_exact": step0_error == 0.0,
        "causal": future_error <= 2e-5,
        "role_parameters_equal": len(role_counts) <= 1,
        "parameter_delta_abs_le_0_5pct": parameter_delta is None or abs(parameter_delta) <= 0.005,
        "true_path_used": "TRUE" not in results or results["TRUE"]["role_path_used"],
        "wall_time_ratio_le_1_25": time_ratio is None or time_ratio <= 1.25,
        "tf_gap_ge_0_15": gains.get("TF_minus_TRUE", -math.inf) >= 0.15,
        "gi_partial_address_gain_ge_0_15": gains.get("GI_minus_TRUE", -math.inf) >= 0.15,
        "true_not_worse_than_shuffle": gains.get("SHUFFLE_minus_TRUE", -math.inf) >= 0.0,
    }
    technical_names = (
        "finite", "step0_exact", "causal", "role_parameters_equal",
        "parameter_delta_abs_le_0_5pct", "true_path_used",
    )
    if args.smoke:
        verdict = "LRTRSL_SMOKE_PASS" if all(gates[name] for name in technical_names) else "LRTRSL_SMOKE_FAIL"
    elif all(arm in arms for arm in ("TF", "GI", "TRUE", "SHUFFLE")):
        verdict = "PROMOTE_LRTRSL_TO_3SEED_4X" if all(gates.values()) else "KILL_LRTRSL_SCREEN_GATE_FAIL"
    else:
        verdict = "LRTRSL_PARTIAL_MEASUREMENT"
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": vars(args) | {"arms_parsed": arms},
        "device": {
            "name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "total_memory": torch.cuda.get_device_properties(0).total_memory if device.type == "cuda" else 0,
            "amp_dtype": str(amp_dtype),
        },
        "provenance": {
            "code_sha256": common.sha256_file(Path(__file__).resolve()),
            "dependency_693_sha256": common.sha256_file(Path(g693.__file__).resolve()),
            "dependency_683_sha256": common.sha256_file(Path(g683.__file__).resolve()),
            "cache_sha256": common.sha256_file(common.CACHE),
            "train_sha256": common.sha256_array(train),
            "val_sha256": common.sha256_array(val),
            "schedule_sha256": common.sha256_array(schedule),
            "eval_starts_sha256": common.sha256_array(eval_starts),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "role_map_audit": map_audit,
        "audits": {
            "parameter_counts": counts,
            "parameter_delta_true_vs_tf": parameter_delta,
            "wall_time_ratio_true_vs_tf": time_ratio,
            "step0_max_abs_error": step0_error,
            "future_prefix_max_abs_error": future_error,
        },
        "arms": results,
        "final_bpc": bpc,
        "gains": gains,
        "gates": gates,
        "claim_boundary": "One-seed compute-matched low-rank partial-address state lattice screen.",
    }
    common.atomic_json(Path(args.output), report)
    print(json.dumps({"verdict": verdict, "final_bpc": bpc, "gains": gains, "gates": gates}, ensure_ascii=False, indent=2))
    return report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--output", default=str(OUT))
    value.add_argument("--arms", default="TF,GI,TRUE,SHUFFLE")
    value.add_argument("--train-chars", type=int, default=50_000_000)
    value.add_argument("--seq-len", type=int, default=128)
    value.add_argument("--batch-size", type=int, default=2)
    value.add_argument("--steps", type=int, default=1000)
    value.add_argument("--hidden", type=int, default=480)
    value.add_argument("--layers", type=int, default=7)
    value.add_argument("--heads", type=int, default=12)
    value.add_argument("--basis", type=int, default=8)
    value.add_argument("--bank-width", type=int, default=32)
    value.add_argument("--tf-ff", type=int, default=1280)
    value.add_argument("--lrtrsl-ff", type=int, default=1768)
    value.add_argument("--lr", type=float, default=3e-4)
    value.add_argument("--eval-windows", type=int, default=64)
    value.add_argument("--eval-batch", type=int, default=8)
    value.add_argument("--eval-every", type=int, default=100)
    value.add_argument("--seed", type=int, default=SEED)
    value.add_argument("--checkpoint-blocks", action="store_true")
    value.add_argument("--allow-cpu", action="store_true")
    value.add_argument("--smoke", action="store_true")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.smoke:
        args.output = str(ROOT / "GLIM3_694_LRTRSL_SMOKE.json")
        args.arms = "GI,TRUE,TOKEN,SHUFFLE"
        args.train_chars = 100_000
        args.seq_len = 16
        args.batch_size = 2
        args.steps = 2
        args.hidden = 64
        args.layers = 1
        args.heads = 4
        args.basis = 4
        args.bank_width = 8
        args.tf_ff = 176
        args.lrtrsl_ff = 240
        args.eval_windows = 4
        args.eval_batch = 2
        args.eval_every = 1
    run(args)


if __name__ == "__main__":
    main()
