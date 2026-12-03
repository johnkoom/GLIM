#!/usr/bin/env python3
"""GLIM77: one-seed direct probe of selective 4x4 BD-LRU state mixing.

The default self-test is CPU-only.  CUDA preflight and run are explicit and
are intentionally not invoked during construction of this artifact.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import itertools
import json
import math
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_61P_BACKBONE_TOURNAMENT as base


EXPERIMENT = "GLIM_77_BDLRU4_SELECTIVE_BLOCK_MIXING"
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name("GLIM_77_BDLRU4_SELECTIVE_BLOCK_MIXING_CARD.md")
EXPECTED_CARD_SHA256 = (
    "8be74f44818b9adec6ebf356a8229f0ccd12f762ad2a6e06da3580cf5f90a8cf"
)
UPSTREAM_SOURCE_HASHES = {
    "GLIM_61P_BACKBONE_TOURNAMENT.py": (
        "974b76d5d3efce10985931098dab35eea8d48dc91d58b3f29838a6153efc6236"
    ),
    "GLIM_76_HGRN1_NO_FLOOR_MULTISEED_CONFIRMATION.py": (
        "d2cbc65bbc18a59d84cceba32db1d9da94774e0f925081a4f90b6af8b825b261"
    ),
}
EXPECTED_DATA_SHA256 = (
    "b24d2f1fcab24536774606f0f6b198aec647561e72f36cfbfdf7968d5b245737"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3"
)

ARMS = ("bd4", "diag_capacity", "rwkv")
CONDITIONS = ("true", "shuffle")
SEED = 77_001
PREFLIGHT_SEED = 77_999
SOURCE_CHARACTERS = 600_000
TRAIN_END = 450_000
DISCOVERY_END = 500_000
GAP_END = 550_000
CONFIRMATION_END = 600_000
TIME_LIMIT_SECONDS = 570.0
PREFLIGHT_TIME_LIMIT_SECONDS = 180.0
ACTIVE_TIME_LIMIT_SECONDS = TIME_LIMIT_SECONDS

BLOCK_SIZE = 4
BLOCK_COUNT = 16
STATE_WIDTH = BLOCK_SIZE * BLOCK_COUNT
BD_GATE_CHOICES = BLOCK_SIZE + 1
DIAG_GATE_CHOICES = 2
OUTPUT_CHARACTERS = 48
PROMPTS = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "옛날 어느 작은 마을에",
)

ROW_SUM_ATOL = 1e-6
STATE_BOUND_ATOL = 1e-10
CORE_FORWARD_ATOL = 1e-10
CORE_LOSS_ATOL = 1e-12
CORE_GRADIENT_ATOL = 1e-9
CORE_STEP_ATOL = 1e-10
ABLATION_DIFFERENCE_ATOL = 1e-5
EXPECTED_JUDGE_CHECKS = {
    "all_direct_and_learning_gates",
    "discovery_better_than_diag_by_0.02",
    "discovery_better_than_rwkv_by_0.02",
    "unseen_better_than_diag_by_0.02",
    "unseen_better_than_rwkv_by_0.02",
    "bd_absolute_shuffle_unseen_gap_at_least_0.02",
    "repetition_not_above_strongest_control",
    "prompt4gram_not_above_strongest_control",
    "unique_not_below_strongest_control",
    "valid_not_below_strongest_control",
}


class DirectGateFailure(RuntimeError):
    """A registered direct-activation gate failed validly."""

    def __init__(self, message: str, payload: dict | None = None) -> None:
        super().__init__(message)
        self.payload = payload


class LearningGateFailure(RuntimeError):
    """A registered 60-step learning or trained-ablation gate failed validly."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def structure_schema_sha256(value: object) -> str:
    schema: list[tuple[str, str]] = []

    def walk(item: object, path: str) -> None:
        if isinstance(item, dict):
            schema.append((path, "dict"))
            for key in sorted(item):
                walk(item[key], f"{path}/{key}")
        elif isinstance(item, list):
            schema.append((path, "list"))
            for index, child in enumerate(item):
                walk(child, f"{path}/{index}")
        else:
            schema.append((path, type(item).__name__))

    walk(value, "root")
    return sha256_bytes(
        json.dumps(schema, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


def verify_frozen_sources() -> dict[str, str]:
    if not CARD_PATH.is_file():
        raise RuntimeError(f"registered card missing: {CARD_PATH}")
    card_sha = sha256_file(CARD_PATH)
    if card_sha != EXPECTED_CARD_SHA256:
        raise RuntimeError(
            "registered card SHA256 mismatch before data/CUDA access: "
            f"expected={EXPECTED_CARD_SHA256} actual={card_sha}"
        )
    observed = {str(CARD_PATH): card_sha}
    for filename, expected in UPSTREAM_SOURCE_HASHES.items():
        path = SCRIPT_PATH.with_name(filename)
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"frozen source SHA256 mismatch: {filename} "
                f"expected={expected} actual={actual}"
            )
        observed[str(path)] = actual
    observed[str(SCRIPT_PATH)] = sha256_file(SCRIPT_PATH)
    return observed


def check_deadline(global_start: float, stage: str) -> None:
    elapsed = time.perf_counter() - global_start
    if elapsed > ACTIVE_TIME_LIMIT_SECONDS:
        raise TimeoutError(
            f"global {ACTIVE_TIME_LIMIT_SECONDS:.0f}s deadline reached during "
            f"{stage}; elapsed={elapsed:.6f}"
        )


def gradient_norm(parameters: Iterable[nn.Parameter]) -> float:
    total = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            total += float(parameter.grad.detach().float().square().sum().cpu())
    return math.sqrt(total)


class BDLRU4TimeMixing(nn.Module):
    """Selective block recurrence or parameter-exact diagonal capacity control."""

    def __init__(self, mode: str) -> None:
        super().__init__()
        if mode not in {"bd4", "diag_capacity"}:
            raise ValueError(mode)
        self.mode = mode
        # Common modules are constructed first so same-seed arms have exact
        # value/output initial tensors despite their different gate schemas.
        self.value = nn.Linear(base.HIDDEN, STATE_WIDTH, bias=True)
        self.output = nn.Linear(STATE_WIDTH, base.HIDDEN, bias=False)
        if mode == "bd4":
            self.gate = nn.Linear(
                base.HIDDEN,
                BLOCK_COUNT * BLOCK_SIZE * BD_GATE_CHOICES,
                bias=True,
            )
            self.capacity_mlp: nn.Module | None = None
        else:
            self.gate = nn.Linear(
                base.HIDDEN,
                BLOCK_COUNT * BLOCK_SIZE * DIAG_GATE_CHOICES,
                bias=True,
            )
            self.capacity_mlp = nn.Sequential(
                nn.Linear(base.HIDDEN, base.HIDDEN, bias=True),
                nn.GELU(),
                nn.Linear(base.HIDDEN, base.HIDDEN, bias=True),
            )
        self.last_diagnostics: dict[str, torch.Tensor] = {}

    def transition_inputs(
        self, x_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        value = self.value(x_t).view(-1, BLOCK_COUNT, BLOCK_SIZE)
        choices = BD_GATE_CHOICES if self.mode == "bd4" else DIAG_GATE_CHOICES
        logits = self.gate(x_t).view(
            -1, BLOCK_COUNT, BLOCK_SIZE, choices
        )
        return value, torch.softmax(logits, dim=-1)

    def step(
        self,
        x_t: torch.Tensor,
        state: torch.Tensor,
        forced_mode: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if x_t.ndim != 2 or x_t.shape[-1] != base.HIDDEN:
            raise ValueError("x_t must have shape [B,96]")
        if state.shape != (x_t.shape[0], BLOCK_COUNT, BLOCK_SIZE):
            raise ValueError("state must have shape [B,16,4]")
        value, probabilities = self.transition_inputs(x_t)
        active_mode = forced_mode or self.mode
        if self.mode == "bd4":
            input_weight = probabilities[..., 0]
            state_weights = probabilities[..., 1:]
            if active_mode == "bd4":
                next_state = torch.einsum(
                    "bqij,bqj->bqi", state_weights, state
                ) + input_weight * value
            elif active_mode == "diag_collapse":
                carry = state_weights.sum(dim=-1)
                next_state = carry * state + input_weight * value
            else:
                raise ValueError(active_mode)
            capacity = None
        else:
            if active_mode != "diag_capacity":
                raise ValueError(active_mode)
            input_weight = probabilities[..., 0]
            self_weight = probabilities[..., 1]
            next_state = self_weight * state + input_weight * value
            assert self.capacity_mlp is not None
            capacity = self.capacity_mlp(x_t)
        output = self.output(next_state.flatten(1))
        if capacity is not None:
            output = output + capacity
        return output, next_state, probabilities, value

    def forward_with_state(
        self,
        x: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        forced_mode: str | None = None,
        collect_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3 or x.shape[-1] != base.HIDDEN:
            raise ValueError("x must have shape [B,T,96]")
        state = (
            torch.zeros(
                x.shape[0],
                BLOCK_COUNT,
                BLOCK_SIZE,
                dtype=x.dtype,
                device=x.device,
            )
            if initial_state is None
            else initial_state
        )
        outputs = []
        states = []
        probabilities = []
        values = []
        for index in range(x.shape[1]):
            output, state, probs, value = self.step(
                x[:, index], state, forced_mode=forced_mode
            )
            outputs.append(output)
            if collect_diagnostics:
                states.append(state.detach())
                probabilities.append(probs.detach())
                values.append(value.detach())
        result = torch.stack(outputs, dim=1)
        if collect_diagnostics:
            self.last_diagnostics = {
                "states": torch.stack(states, dim=1),
                "probabilities": torch.stack(probabilities, dim=1),
                "values": torch.stack(values, dim=1),
                "output_finite": torch.isfinite(result.detach()).all(),
                "state_finite": torch.isfinite(state.detach()).all(),
            }
        else:
            self.last_diagnostics = {}
        return result, state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_state(x)[0]


class BDLRU4Block(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(base.HIDDEN)
        self.norm2 = nn.LayerNorm(base.HIDDEN)
        self.time_mix = BDLRU4TimeMixing(mode)
        self.channel_mix = nn.Sequential(
            nn.Linear(base.HIDDEN, base.HIDDEN * 4),
            nn.GELU(),
            nn.Linear(base.HIDDEN * 4, base.HIDDEN),
        )

    def forward(
        self,
        x: torch.Tensor,
        forced_mode: str | None = None,
        collect_diagnostics: bool = False,
    ) -> torch.Tensor:
        mixed, _ = self.time_mix.forward_with_state(
            self.norm1(x),
            forced_mode=forced_mode,
            collect_diagnostics=collect_diagnostics,
        )
        x = x + mixed
        return x + self.channel_mix(self.norm2(x))


class BDLRU4Backbone(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode
        self.blocks = nn.ModuleList(
            [BDLRU4Block(mode) for _ in range(base.LAYERS)]
        )

    def forward(
        self,
        x: torch.Tensor,
        forced_mode: str | None = None,
        collect_diagnostics: bool = False,
    ) -> torch.Tensor:
        for block in self.blocks:
            x = block(
                x,
                forced_mode=forced_mode,
                collect_diagnostics=collect_diagnostics,
            )
        return x


class GLIM77Model(nn.Module):
    def __init__(self, table: torch.Tensor, arm_name: str, shared_seed: int) -> None:
        super().__init__()
        if arm_name not in ARMS:
            raise ValueError(arm_name)
        self.arm_name = arm_name
        self.projection = base.GLIMProjection(table)
        self.backbone: nn.Module
        if arm_name == "rwkv":
            self.backbone = base.RWKVBackbone()
        else:
            self.backbone = BDLRU4Backbone(arm_name)
        self.head = nn.Linear(base.HIDDEN, table.shape[0])
        self.reset_shared_parameters(shared_seed)

    def reset_shared_parameters(self, shared_seed: int) -> None:
        generator = torch.Generator(device="cpu").manual_seed(shared_seed)
        nn.init.xavier_uniform_(self.projection.linear.weight, generator=generator)
        nn.init.zeros_(self.projection.linear.bias)
        nn.init.ones_(self.projection.norm.weight)
        nn.init.zeros_(self.projection.norm.bias)
        nn.init.xavier_uniform_(self.head.weight, generator=generator)
        nn.init.zeros_(self.head.bias)

    def hidden(
        self,
        token_ids: torch.Tensor,
        forced_mode: str | None = None,
        collect_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        projected = self.projection(token_ids)
        if isinstance(self.backbone, BDLRU4Backbone):
            hidden = self.backbone(
                projected,
                forced_mode=forced_mode,
                collect_diagnostics=collect_diagnostics,
            )
        else:
            if forced_mode is not None:
                raise ValueError("forced mode is only valid for BD arms")
            hidden = self.backbone(projected)
        return projected, hidden

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden(token_ids)[1])


def _build_raw_model(
    table: torch.Tensor, arm_name: str, seed: int
) -> GLIM77Model:
    base.seed_everything(seed)
    return GLIM77Model(table, arm_name, shared_seed=seed + 100_000)


def _common_parameter_names(model: GLIM77Model) -> list[str]:
    allowed_fragments = (
        "projection.",
        "head.",
        ".norm1.",
        ".norm2.",
        ".channel_mix.",
        ".time_mix.value.",
        ".time_mix.output.",
    )
    return [
        name
        for name, _ in model.named_parameters()
        if any(fragment in name for fragment in allowed_fragments)
    ]


def _copy_bd_common_parameters(
    authority: GLIM77Model, target: GLIM77Model
) -> None:
    if authority.arm_name != "bd4" or target.arm_name != "diag_capacity":
        raise ValueError("common copy requires bd4 -> diag_capacity")
    authority_parameters = dict(authority.named_parameters())
    target_parameters = dict(target.named_parameters())
    names = _common_parameter_names(authority)
    with torch.no_grad():
        for name in names:
            source = authority_parameters[name]
            destination = target_parameters.get(name)
            if destination is None or destination.shape != source.shape:
                raise RuntimeError(f"common parameter shape mismatch: {name}")
            destination.copy_(source)


def build_model(table: torch.Tensor, arm_name: str, seed: int) -> GLIM77Model:
    model = _build_raw_model(table, arm_name, seed)
    if arm_name == "diag_capacity":
        authority = _build_raw_model(table, "bd4", seed)
        _copy_bd_common_parameters(authority, model)
        del authority
    return model


def tensor_map_sha256(items: Iterable[tuple[str, torch.Tensor]]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(items):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def parameter_schema_sha256(model: nn.Module) -> str:
    schema = [
        (name, str(parameter.dtype), list(parameter.shape), parameter.requires_grad)
        for name, parameter in model.named_parameters()
    ]
    return sha256_bytes(
        json.dumps(schema, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


def parameter_contract(table: torch.Tensor, seed: int = SEED) -> dict:
    models = {arm: build_model(table, arm, seed) for arm in ARMS}
    counts = {
        arm: {
            "total": base.count_parameters(model)[0],
            "backbone": base.count_parameters(model)[1],
            "schema_sha256": parameter_schema_sha256(model),
        }
        for arm, model in models.items()
    }
    bd_parameters = dict(models["bd4"].named_parameters())
    diag_parameters = dict(models["diag_capacity"].named_parameters())
    common_suffixes = (
        "time_mix.value.weight",
        "time_mix.value.bias",
        "time_mix.output.weight",
    )
    common_pairs = []
    for bd_name, bd_parameter in bd_parameters.items():
        if not bd_name.endswith(common_suffixes):
            continue
        diag_parameter = diag_parameters.get(bd_name)
        common_pairs.append(
            diag_parameter is not None
            and torch.equal(bd_parameter, diag_parameter)
        )
    bd_ratio = counts["bd4"]["total"] / counts["rwkv"]["total"]
    diag_ratio = counts["diag_capacity"]["total"] / counts["rwkv"]["total"]
    result = {
        "counts": counts,
        "bd_diag_total_exact": counts["bd4"]["total"]
        == counts["diag_capacity"]["total"],
        "bd_diag_backbone_exact": counts["bd4"]["backbone"]
        == counts["diag_capacity"]["backbone"],
        "common_value_output_initial_values_exact": bool(common_pairs)
        and all(common_pairs),
        "common_value_output_tensor_count": len(common_pairs),
        "bd_over_rwkv_total_ratio": bd_ratio,
        "diag_over_rwkv_total_ratio": diag_ratio,
        "both_within_five_percent": abs(bd_ratio - 1.0) <= 0.05
        and abs(diag_ratio - 1.0) <= 0.05,
        "expected_counts_exact": counts["rwkv"]['total'] == 477_953
        and counts["rwkv"]['backbone'] == 223_680
        and counts["bd4"]['total'] == 490_241
        and counts["bd4"]['backbone'] == 235_968
        and counts["diag_capacity"]['total'] == 490_241
        and counts["diag_capacity"]['backbone'] == 235_968,
        "state_width": STATE_WIDTH,
        "block_count": BLOCK_COUNT,
        "block_size": BLOCK_SIZE,
    }
    del models
    gc.collect()
    return result


def parameter_contract_pass(contract: dict) -> bool:
    return bool(
        contract["bd_diag_total_exact"]
        and contract["bd_diag_backbone_exact"]
        and contract["common_value_output_initial_values_exact"]
        and contract["common_value_output_tensor_count"] == base.LAYERS * 3
        and contract["both_within_five_percent"]
        and contract["expected_counts_exact"]
        and contract["state_width"] == 64
        and contract["block_count"] == 16
        and contract["block_size"] == 4
    )


def _offdiagonal_gate_gradient_norm(module: BDLRU4TimeMixing) -> float:
    if module.mode != "bd4" or module.gate.weight.grad is None:
        return 0.0
    gradient = module.gate.weight.grad.detach().view(
        BLOCK_COUNT, BLOCK_SIZE, BD_GATE_CHOICES, base.HIDDEN
    )
    mask = torch.zeros(
        BLOCK_COUNT,
        BLOCK_SIZE,
        BD_GATE_CHOICES,
        dtype=torch.bool,
        device=gradient.device,
    )
    for row in range(BLOCK_SIZE):
        for source in range(BLOCK_SIZE):
            if source != row:
                mask[:, row, source + 1] = True
    return float(gradient[mask].float().square().sum().sqrt().cpu())


def _offdiagonal_probability_mass(probabilities: torch.Tensor) -> torch.Tensor:
    if probabilities.shape[-1] != BD_GATE_CHOICES:
        raise ValueError("off-diagonal mass requires five-way BD gates")
    state_weights = probabilities[..., 1:]
    mask = ~torch.eye(
        BLOCK_SIZE, dtype=torch.bool, device=probabilities.device
    )
    return (
        state_weights
        * mask.view(*([1] * (state_weights.ndim - 2)), BLOCK_SIZE, BLOCK_SIZE)
    ).sum(dim=-1).mean()


def direct_activation_probe(
    model: GLIM77Model,
    train_ids: torch.Tensor,
    starts: np.ndarray,
    heldout_ids: torch.Tensor,
    device: torch.device,
) -> dict:
    model.train()
    x, y = base.make_batch(train_ids, starts.tolist(), heldout_ids, device)
    model.zero_grad(set_to_none=True)
    projected, hidden = model.hidden(x, collect_diagnostics=True)
    logits = model.head(hidden)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100
    )
    loss.backward()
    body_grad = gradient_norm(model.backbone.parameters())
    result: dict = {
        "loss_bpc": float(loss.detach().cpu()) / math.log(2.0),
        "activation_delta_mean_abs": float(
            (hidden - projected).detach().abs().mean().cpu()
        ),
        "backbone_grad_norm": body_grad,
        "finite": bool(
            torch.isfinite(loss).item()
            and torch.isfinite(hidden.detach()).all().item()
            and torch.isfinite(logits.detach()).all().item()
            and math.isfinite(body_grad)
        ),
        "input_dtype": str(x.dtype),
        "input_container": "list[int] -> torch.long tensor",
        "frame_width": int(model.projection.struct_table.shape[1]),
    }
    if isinstance(model.backbone, BDLRU4Backbone):
        layers = []
        for block in model.backbone.blocks:
            diagnostics = block.time_mix.last_diagnostics
            probabilities = diagnostics["probabilities"]
            row_sum_error = float(
                (probabilities.sum(dim=-1) - 1.0).abs().max().cpu()
            )
            layer = {
                "row_sum_max_abs_error": row_sum_error,
                "state_finite": bool(diagnostics["state_finite"].item()),
                "output_finite": bool(diagnostics["output_finite"].item()),
                "gate_weight_grad_norm": gradient_norm(
                    (block.time_mix.gate.weight,)
                ),
                "value_grad_norm": gradient_norm(block.time_mix.value.parameters()),
                "output_grad_norm": gradient_norm(block.time_mix.output.parameters()),
            }
            if model.arm_name == "bd4":
                layer["offdiagonal_probability_mass_mean"] = float(
                    _offdiagonal_probability_mass(probabilities).cpu()
                )
                layer["offdiagonal_gate_weight_grad_norm"] = (
                    _offdiagonal_gate_gradient_norm(block.time_mix)
                )
            else:
                assert block.time_mix.capacity_mlp is not None
                layer["capacity_mlp_grad_norm"] = gradient_norm(
                    block.time_mix.capacity_mlp.parameters()
                )
            layers.append(layer)
        result["bdlru"] = {"mode": model.arm_name, "layers": layers}
    model.zero_grad(set_to_none=True)
    return result


def direct_activation_pass(arm_name: str, direct: dict) -> bool:
    common = bool(
        direct["finite"]
        and direct["input_dtype"] == "torch.int64"
        and direct["frame_width"] == 58
        and direct["backbone_grad_norm"] > 1e-6
    )
    if arm_name == "rwkv":
        return common
    layers = direct["bdlru"]["layers"]
    recurrent_common = all(
        layer["row_sum_max_abs_error"] <= ROW_SUM_ATOL
        and layer["state_finite"]
        and layer["output_finite"]
        and layer["gate_weight_grad_norm"] > 1e-6
        and layer["value_grad_norm"] > 1e-6
        and layer["output_grad_norm"] > 1e-6
        for layer in layers
    )
    if arm_name == "bd4":
        return bool(
            common
            and recurrent_common
            and all(
                layer["offdiagonal_probability_mass_mean"] > 0.01
                and layer["offdiagonal_gate_weight_grad_norm"] > 1e-6
                for layer in layers
            )
        )
    return bool(
        common
        and recurrent_common
        and all(layer["capacity_mlp_grad_norm"] > 1e-6 for layer in layers)
    )


@torch.no_grad()
def evaluate_train_gate_bpc(
    model: GLIM77Model,
    train_ids: torch.Tensor,
    starts: list[int],
    heldout_ids: torch.Tensor,
    device: torch.device,
    global_start: float,
    stage: str,
    score_calls: dict[str, int],
    batch_size: int = 16,
) -> tuple[float, int]:
    model.eval()
    loss_sum = 0.0
    count = 0
    for offset in range(0, len(starts), batch_size):
        check_deadline(global_start, f"{stage}/{offset // batch_size}")
        batch_starts = starts[offset : offset + batch_size]
        x, y = base.make_batch(train_ids, batch_starts, heldout_ids, device)
        logits = model(x)
        score_calls["train_gate_evaluation"] += 1
        losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            y.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(y)
        mask = y.ne(-100)
        loss_sum += float(losses[mask].sum().cpu())
        count += int(mask.sum().cpu())
    if count == 0:
        return float("nan"), 0
    return (loss_sum / count) / math.log(2.0), count


@torch.no_grad()
def evaluate_discovery_bpc(
    model: GLIM77Model,
    discovery_ids: torch.Tensor,
    starts: list[int],
    heldout_ids: torch.Tensor,
    device: torch.device,
    rare_only: bool,
    global_start: float,
    stage: str,
    score_calls: dict[str, int],
    batch_size: int = 16,
) -> tuple[float, int]:
    model.eval()
    loss_sum = 0.0
    count = 0
    counter_key = "discovery_unseen" if rare_only else "discovery_regular"
    for offset in range(0, len(starts), batch_size):
        check_deadline(global_start, f"{stage}/{offset // batch_size}")
        batch_starts = starts[offset : offset + batch_size]
        x, y, rare_mask = base.make_eval_batch(
            discovery_ids, batch_starts, heldout_ids, device
        )
        logits = model(x)
        score_calls[counter_key] += 1
        losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            y.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(y)
        mask = rare_mask if rare_only else y.ne(-100)
        loss_sum += float(losses[mask].sum().cpu())
        count += int(mask.sum().cpu())
    if count == 0:
        return float("nan"), 0
    return (loss_sum / count) / math.log(2.0), count


def token_ngrams(ids: list[int], width: int) -> set[tuple[int, ...]]:
    return {
        tuple(ids[index : index + width])
        for index in range(max(0, len(ids) - width + 1))
    }


def jaccard(left: set[tuple[int, ...]], right: set[tuple[int, ...]]) -> float:
    union = left | right
    return len(left & right) / max(1, len(union))


def sequence_metrics(ids: list[int]) -> dict:
    trigrams = [
        tuple(ids[index : index + 3])
        for index in range(max(0, len(ids) - 2))
    ]
    return {
        "trigram_repetition_rate": 1.0
        - len(set(trigrams)) / max(1, len(trigrams)),
        "unique_character_ratio": len(set(ids)) / max(1, len(ids)),
        "valid_character_ratio": sum(token_id != 0 for token_id in ids)
        / max(1, len(ids)),
    }


def choose_next_id(logits: torch.Tensor, exclude_reserved_row: bool) -> int:
    scores = logits.float()
    if exclude_reserved_row:
        scores = scores.clone()
        scores[0] = -torch.inf
    return int(scores.argmax().item())


@torch.no_grad()
def generate_one(
    model: GLIM77Model,
    prompt: str,
    vocab_chars: str,
    device: torch.device,
    global_start: float,
    score_calls: dict[str, int],
    exclude_reserved_row: bool,
) -> dict:
    char_to_id = {character: index + 1 for index, character in enumerate(vocab_chars)}
    ids = [char_to_id.get(character, 0) for character in prompt]
    generated: list[int] = []
    model.eval()
    for output_index in range(OUTPUT_CHARACTERS):
        check_deadline(global_start, f"generation/{prompt}/{output_index}")
        context = ids[-base.SEQ_LEN :]
        x = torch.tensor(context, dtype=torch.long, device=device).unsqueeze(0)
        next_id = choose_next_id(
            model(x)[0, -1], exclude_reserved_row=exclude_reserved_row
        )
        score_calls["generation"] += 1
        ids.append(next_id)
        generated.append(next_id)
    return {
        "prompt": prompt,
        "exclude_reserved_row": exclude_reserved_row,
        "generated": base.decode_ids(generated, vocab_chars),
        "generated_ids": generated,
        **sequence_metrics(generated),
    }


def summarize_generations(generations: list[dict]) -> dict:
    overlaps = [
        jaccard(
            token_ngrams(left["generated_ids"], 4),
            token_ngrams(right["generated_ids"], 4),
        )
        for left, right in itertools.combinations(generations, 2)
    ]
    return {
        "prompts": generations,
        "mean_trigram_repetition_rate": float(
            np.mean([row["trigram_repetition_rate"] for row in generations])
        ),
        "mean_pairwise_4gram_jaccard": float(np.mean(overlaps)),
        "mean_unique_character_ratio": float(
            np.mean([row["unique_character_ratio"] for row in generations])
        ),
        "mean_valid_character_ratio": float(
            np.mean([row["valid_character_ratio"] for row in generations])
        ),
    }


@torch.no_grad()
def evaluate_output(
    model: GLIM77Model,
    vocab_chars: str,
    device: torch.device,
    global_start: float,
    score_calls: dict[str, int],
) -> dict:
    raw = [
        generate_one(
            model,
            prompt,
            vocab_chars,
            device,
            global_start,
            score_calls,
            exclude_reserved_row=False,
        )
        for prompt in PROMPTS
    ]
    masked = [
        generate_one(
            model,
            prompt,
            vocab_chars,
            device,
            global_start,
            score_calls,
            exclude_reserved_row=True,
        )
        for prompt in PROMPTS
    ]
    return {
        "raw_greedy": summarize_generations(raw),
        "reserved_row_excluded_greedy": summarize_generations(masked),
        "primary_output_contract": (
            "candidate-free greedy next-character output; only reserved row 0 excluded"
        ),
        "prompt_count": len(PROMPTS),
        "characters_per_prompt": OUTPUT_CHARACTERS,
    }


def output_contract_pass(row: dict) -> bool:
    output = row.get("output")
    if output is None:
        return row["condition"] == "shuffle"
    raw = output.get("raw_greedy", {})
    masked = output.get("reserved_row_excluded_greedy", {})
    raw_prompts = raw.get("prompts", [])
    masked_prompts = masked.get("prompts", [])
    summary_values = [
        raw.get("mean_trigram_repetition_rate"),
        raw.get("mean_pairwise_4gram_jaccard"),
        raw.get("mean_unique_character_ratio"),
        raw.get("mean_valid_character_ratio"),
        masked.get("mean_trigram_repetition_rate"),
        masked.get("mean_pairwise_4gram_jaccard"),
        masked.get("mean_unique_character_ratio"),
        masked.get("mean_valid_character_ratio"),
    ]
    return bool(
        row["condition"] == "true"
        and len(raw_prompts) == len(PROMPTS)
        and len(masked_prompts) == len(PROMPTS)
        and [item.get("prompt") for item in raw_prompts] == list(PROMPTS)
        and [item.get("prompt") for item in masked_prompts] == list(PROMPTS)
        and all(
            len(item.get("generated_ids", [])) == OUTPUT_CHARACTERS
            for item in raw_prompts + masked_prompts
        )
        and all(
            item.get("exclude_reserved_row") is False for item in raw_prompts
        )
        and all(
            item.get("exclude_reserved_row") is True for item in masked_prompts
        )
        and all(
            isinstance(value, (int, float)) and math.isfinite(float(value))
            for value in summary_values
        )
        and masked.get("mean_valid_character_ratio") == 1.0
        and all(
            token_id != 0
            for item in masked_prompts
            for token_id in item.get("generated_ids", [])
        )
        and output.get("primary_output_contract")
        == "candidate-free greedy next-character output; only reserved row 0 excluded"
    )


def score_integrity_contract(
    rows: list[dict], unseen_minimum: int
) -> dict:
    exact_tuples = [(row.get("arm"), row.get("condition")) for row in rows]
    expected_tuples = {
        (arm, condition) for arm in ARMS for condition in CONDITIONS
    }
    regular_counts = [int(row.get("discovery_tokens", 0)) for row in rows]
    unseen_counts = [
        int(row.get("discovery_unseen_tokens", 0)) for row in rows
    ]
    bpc_values = [
        row.get(field)
        for row in rows
        for field in ("discovery_bpc", "discovery_unseen_bpc")
    ]
    checks = {
        "six_exact_unique_arm_condition_rows": len(exact_tuples) == 6
        and set(exact_tuples) == expected_tuples
        and len(set(exact_tuples)) == len(exact_tuples),
        "all_discovery_bpc_values_finite": all(
            isinstance(value, (int, float)) and math.isfinite(float(value))
            for value in bpc_values
        ),
        "regular_tokens_positive_and_exact_same": bool(regular_counts)
        and min(regular_counts) > 0
        and len(set(regular_counts)) == 1,
        "unseen_tokens_meet_minimum_and_exact_same": bool(unseen_counts)
        and min(unseen_counts) >= unseen_minimum
        and len(set(unseen_counts)) == 1,
        "three_true_raw_masked_outputs_finite_and_contract_valid": all(
            output_contract_pass(row) for row in rows
        )
        and sum(
            row.get("output") is not None
            for row in rows
            if row.get("condition") == "true"
        )
        == 3,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "registered_unseen_token_minimum": unseen_minimum,
        "regular_tokens_per_arm": regular_counts,
        "unseen_tokens_per_arm": unseen_counts,
    }


def require_score_integrity(rows: list[dict], unseen_minimum: int) -> dict:
    receipt = score_integrity_contract(rows, unseen_minimum)
    if not receipt["pass"]:
        raise RuntimeError(f"discovery score integrity failed: {receipt}")
    return receipt


def slice_contract(text: str, ids: torch.Tensor) -> dict[str, dict]:
    specifications = {
        "train": (0, TRAIN_END, "training_and_direct_gate_only"),
        "discovery": (
            TRAIN_END,
            DISCOVERY_END,
            "only_performance_scoring_region",
        ),
        "gap": (
            DISCOVERY_END,
            GAP_END,
            "hash_and_base_rate_only_model_calls_zero",
        ),
        "confirmation": (
            GAP_END,
            CONFIRMATION_END,
            "hash_and_base_rate_only_model_calls_zero",
        ),
    }
    result = {}
    for name, (start, end, use) in specifications.items():
        text_slice = text[start:end]
        id_slice = ids[start:end].contiguous()
        result[name] = {
            "start_inclusive": start,
            "end_exclusive": end,
            "characters": len(text_slice),
            "registered_use": use,
            "text_utf8_sha256": sha256_bytes(text_slice.encode("utf-8")),
            "encoded_ids_sha256": sha256_bytes(id_slice.numpy().tobytes()),
        }
    return result


def raw_rare_sites(ids: torch.Tensor, heldout_ids: torch.Tensor) -> int:
    return int(
        (
            torch.isin(ids[:-1], heldout_ids)
            & ~torch.isin(ids[1:], heldout_ids)
        ).sum()
    )


def trainable_state_sha256(model: nn.Module) -> str:
    return tensor_map_sha256(model.named_parameters())


def common_bd_diag_items(
    model: GLIM77Model,
) -> list[tuple[str, torch.Tensor]]:
    if model.arm_name not in {"bd4", "diag_capacity"}:
        raise ValueError(model.arm_name)
    allowed_names = set(_common_parameter_names(model))
    return [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name in allowed_names
    ]


def initialization_contract(
    true_table: torch.Tensor,
    shuffle_table: torch.Tensor,
    seed: int,
) -> dict:
    true_models = {arm: build_model(true_table, arm, seed) for arm in ARMS}
    shuffle_models = {
        arm: build_model(shuffle_table, arm, seed) for arm in ARMS
    }
    condition_hashes = {
        arm: {
            "true_trainable_state_sha256": trainable_state_sha256(
                true_models[arm]
            ),
            "shuffle_trainable_state_sha256": trainable_state_sha256(
                shuffle_models[arm]
            ),
        }
        for arm in ARMS
    }
    condition_exact = {
        arm: row["true_trainable_state_sha256"]
        == row["shuffle_trainable_state_sha256"]
        for arm, row in condition_hashes.items()
    }
    bd_common_sha = tensor_map_sha256(common_bd_diag_items(true_models["bd4"]))
    diag_common_sha = tensor_map_sha256(
        common_bd_diag_items(true_models["diag_capacity"])
    )
    # Hashes include names, which are shape-compatible and intentionally exact.
    result = {
        "seed": seed,
        "condition_trainable_hashes": condition_hashes,
        "each_body_true_shuffle_trainable_state_exact": condition_exact,
        "all_bodies_true_shuffle_trainable_state_exact": all(
            condition_exact.values()
        ),
        "bd_common_parameter_sha256": bd_common_sha,
        "diag_common_parameter_sha256": diag_common_sha,
        "bd_diag_common_parameter_sha_exact": bd_common_sha == diag_common_sha,
        "common_parameter_tensor_count": len(
            common_bd_diag_items(true_models["bd4"])
        ),
    }
    del true_models, shuffle_models
    gc.collect()
    return result


def initialization_contract_pass(contract: dict) -> bool:
    return bool(
        contract["all_bodies_true_shuffle_trainable_state_exact"]
        and contract["bd_diag_common_parameter_sha_exact"]
        and contract["common_parameter_tensor_count"] == 28
    )


def copy_state_to_cpu(model: GLIM77Model) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


@torch.no_grad()
def trained_bd_diag_collapse_probe(
    model: GLIM77Model,
    train_ids: torch.Tensor,
    starts: np.ndarray,
    heldout_ids: torch.Tensor,
    device: torch.device,
) -> dict:
    if model.arm_name != "bd4" or not isinstance(
        model.backbone, BDLRU4Backbone
    ):
        raise ValueError("trained collapse probe requires bd4")
    model.eval()
    x, _ = base.make_batch(train_ids, starts.tolist(), heldout_ids, device)
    _, candidate_hidden = model.hidden(x, collect_diagnostics=True)
    candidate_states = torch.stack(
        [
            block.time_mix.last_diagnostics["states"]
            for block in model.backbone.blocks
        ],
        dim=2,
    )
    candidate_logits = model.head(candidate_hidden)
    _, collapsed_hidden = model.hidden(
        x, forced_mode="diag_collapse", collect_diagnostics=True
    )
    collapsed_states = torch.stack(
        [
            block.time_mix.last_diagnostics["states"]
            for block in model.backbone.blocks
        ],
        dim=2,
    )
    collapsed_logits = model.head(collapsed_hidden)
    state_token_delta = (candidate_states - collapsed_states).abs().amax(
        dim=(2, 3, 4)
    )
    logit_token_delta = (candidate_logits - collapsed_logits).abs().amax(dim=-1)
    state_rate = float(
        (state_token_delta > ABLATION_DIFFERENCE_ATOL).float().mean().cpu()
    )
    logit_rate = float(
        (logit_token_delta > ABLATION_DIFFERENCE_ATOL).float().mean().cpu()
    )
    return {
        "definition": (
            "same trained five-way softmax; sum four state probabilities into "
            "self carry, preserve input probability, no renormalization; both "
            "full trajectories restart from exact zero state"
        ),
        "comparison_dtype": str(candidate_logits.dtype),
        "absolute_token_threshold": ABLATION_DIFFERENCE_ATOL,
        "relative_tolerance_used": False,
        "state_difference_token_rate": state_rate,
        "logit_difference_token_rate": logit_rate,
        "finite": bool(
            torch.isfinite(candidate_states).all().item()
            and torch.isfinite(collapsed_states).all().item()
            and torch.isfinite(candidate_logits).all().item()
            and torch.isfinite(collapsed_logits).all().item()
        ),
        "pass": bool(state_rate >= 0.10 and logit_rate >= 0.10),
    }


def run_training_arm(
    arm_name: str,
    condition: str,
    seed: int,
    table: torch.Tensor,
    train_ids: torch.Tensor,
    train_starts: np.ndarray,
    train_gate_starts: list[int],
    heldout_ids: torch.Tensor,
    device: torch.device,
    steps: int,
    global_start: float,
    score_calls: dict[str, int],
) -> tuple[dict, dict[str, torch.Tensor]]:
    check_deadline(global_start, f"training/{arm_name}/{condition}/start")
    started = time.perf_counter()
    model = build_model(table, arm_name, seed).to(device)
    total_params, body_params = base.count_parameters(model)
    initial_trainable_sha = trainable_state_sha256(model)
    direct = direct_activation_probe(
        model, train_ids, train_starts[0], heldout_ids, device
    )
    direct_pass = direct_activation_pass(arm_name, direct)
    if not direct_pass:
        partial = {
            "seed": seed,
            "shared_projection_head_seed": seed + 100_000,
            "arm": arm_name,
            "condition": condition,
            "parameters_total": total_params,
            "parameters_backbone": body_params,
            "initial_trainable_state_sha256": initial_trainable_sha,
            "direct_activation": direct,
            "direct_activation_gate_pass": False,
            "learning_gate_pass": False,
            "training": None,
            "discovery_bpc": None,
            "discovery_tokens": 0,
            "discovery_unseen_bpc": None,
            "discovery_unseen_tokens": 0,
            "output": None,
            "arm_elapsed_seconds": time.perf_counter() - started,
        }
        raise DirectGateFailure(
            f"direct gate failed before discovery score: {arm_name}/{condition}",
            payload=partial,
        )
    initial_bpc, initial_tokens = evaluate_train_gate_bpc(
        model,
        train_ids,
        train_gate_starts,
        heldout_ids,
        device,
        global_start,
        f"initial_train_gate/{arm_name}/{condition}",
        score_calls,
    )
    training = base.train_arm(
        model,
        train_ids,
        train_starts,
        heldout_ids,
        device,
        steps,
        global_start,
    )
    final_bpc, final_tokens = evaluate_train_gate_bpc(
        model,
        train_ids,
        train_gate_starts,
        heldout_ids,
        device,
        global_start,
        f"final_train_gate/{arm_name}/{condition}",
        score_calls,
    )
    improvement = initial_bpc - final_bpc
    collapse = (
        trained_bd_diag_collapse_probe(
            model, train_ids, train_starts[0], heldout_ids, device
        )
        if arm_name == "bd4"
        else None
    )
    learning_gate = bool(
        math.isfinite(improvement)
        and improvement >= 0.05
        and (collapse is None or collapse["pass"])
    )
    row = {
        "seed": seed,
        "shared_projection_head_seed": seed + 100_000,
        "arm": arm_name,
        "condition": condition,
        "parameters_total": total_params,
        "parameters_backbone": body_params,
        "initial_trainable_state_sha256": initial_trainable_sha,
        "direct_activation": direct,
        "direct_activation_gate_pass": direct_pass,
        "initial_train_gate_bpc": initial_bpc,
        "initial_train_gate_tokens": initial_tokens,
        "final_train_gate_bpc": final_bpc,
        "final_train_gate_tokens": final_tokens,
        "train_gate_bpc_improvement": improvement,
        "trained_bd_diag_collapse": collapse,
        "learning_gate_pass": learning_gate,
        "training": training,
        "discovery_bpc": None,
        "discovery_tokens": 0,
        "discovery_unseen_bpc": None,
        "discovery_unseen_tokens": 0,
        "output": None,
        "arm_elapsed_seconds": time.perf_counter() - started,
    }
    state = copy_state_to_cpu(model)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    check_deadline(global_start, f"training/{arm_name}/{condition}/done")
    return row, state


def raw_direct_and_learning_pass(row: dict) -> bool:
    direct = row["direct_activation"]
    direct_ok = bool(
        direct["finite"]
        and direct["input_dtype"] == "torch.int64"
        and direct["frame_width"] == 58
        and direct["backbone_grad_norm"] > 1e-6
        and direct_activation_pass(row["arm"], direct)
    )
    improvement = float(row["train_gate_bpc_improvement"])
    learning_ok = math.isfinite(improvement) and improvement >= 0.05
    if row["arm"] == "bd4":
        collapse = row.get("trained_bd_diag_collapse") or {}
        learning_ok = bool(
            learning_ok
            and collapse.get("finite") is True
            and collapse.get("absolute_token_threshold") == 1e-5
            and collapse.get("relative_tolerance_used") is False
            and collapse.get("state_difference_token_rate", 0.0) >= 0.10
            and collapse.get("logit_difference_token_rate", 0.0) >= 0.10
        )
    return bool(direct_ok and learning_ok and row["learning_gate_pass"])


def open_discovery_scoring(
    rows: list[dict],
    trained_states: dict[tuple[str, str], dict[str, torch.Tensor]],
    tables: dict[str, torch.Tensor],
    seed: int,
    discovery_ids: torch.Tensor,
    regular_starts: list[int],
    rare_starts: list[int],
    heldout_ids: torch.Tensor,
    vocab_chars: str,
    device: torch.device,
    global_start: float,
    score_calls: dict[str, int],
) -> None:
    indexed = {(row["arm"], row["condition"]): row for row in rows}
    for arm_name in ARMS:
        for condition in CONDITIONS:
            check_deadline(global_start, f"discovery/{arm_name}/{condition}")
            model = build_model(tables[condition], arm_name, seed).to(device)
            model.load_state_dict(
                trained_states[(arm_name, condition)], strict=True
            )
            bpc, tokens = evaluate_discovery_bpc(
                model,
                discovery_ids,
                regular_starts,
                heldout_ids,
                device,
                False,
                global_start,
                f"discovery_regular/{arm_name}/{condition}",
                score_calls,
            )
            unseen, unseen_tokens = evaluate_discovery_bpc(
                model,
                discovery_ids,
                rare_starts,
                heldout_ids,
                device,
                True,
                global_start,
                f"discovery_unseen/{arm_name}/{condition}",
                score_calls,
            )
            if not (
                math.isfinite(bpc)
                and math.isfinite(unseen)
                and tokens > 0
                and unseen_tokens > 0
            ):
                raise RuntimeError(
                    f"non-finite or empty discovery score: {arm_name}/{condition}"
                )
            row = indexed[(arm_name, condition)]
            row["discovery_bpc"] = bpc
            row["discovery_tokens"] = tokens
            row["discovery_unseen_bpc"] = unseen
            row["discovery_unseen_tokens"] = unseen_tokens
            if condition == "true":
                row["output"] = evaluate_output(
                    model,
                    vocab_chars,
                    device,
                    global_start,
                    score_calls,
                )
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


def judge(rows: list[dict]) -> dict:
    paired: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        paired[row["arm"]][row["condition"]] = row
    missing = [
        f"{arm}/{condition}"
        for arm in ARMS
        for condition in CONDITIONS
        if condition not in paired[arm]
    ]
    if missing:
        return {
            "decision": "INCOMPLETE",
            "authorize_glim78": False,
            "missing": missing,
        }
    bd = paired["bd4"]["true"]
    bd_shuffle = paired["bd4"]["shuffle"]
    diag = paired["diag_capacity"]["true"]
    rwkv = paired["rwkv"]["true"]
    bd_masked = bd["output"]["reserved_row_excluded_greedy"]
    diag_masked = diag["output"]["reserved_row_excluded_greedy"]
    rwkv_masked = rwkv["output"]["reserved_row_excluded_greedy"]
    bd_raw = bd["output"]["raw_greedy"]
    diag_raw = diag["output"]["raw_greedy"]
    rwkv_raw = rwkv["output"]["raw_greedy"]
    checks = {
        "all_direct_and_learning_gates": all(
            raw_direct_and_learning_pass(row) for row in rows
        ),
        "discovery_better_than_diag_by_0.02": bd["discovery_bpc"]
        <= diag["discovery_bpc"] - 0.02,
        "discovery_better_than_rwkv_by_0.02": bd["discovery_bpc"]
        <= rwkv["discovery_bpc"] - 0.02,
        "unseen_better_than_diag_by_0.02": bd["discovery_unseen_bpc"]
        <= diag["discovery_unseen_bpc"] - 0.02,
        "unseen_better_than_rwkv_by_0.02": bd["discovery_unseen_bpc"]
        <= rwkv["discovery_unseen_bpc"] - 0.02,
        "bd_absolute_shuffle_unseen_gap_at_least_0.02": (
            bd_shuffle["discovery_unseen_bpc"] - bd["discovery_unseen_bpc"]
        )
        >= 0.02,
        "repetition_not_above_strongest_control": bd_masked[
            "mean_trigram_repetition_rate"
        ]
        <= min(
            diag_masked["mean_trigram_repetition_rate"],
            rwkv_masked["mean_trigram_repetition_rate"],
        ),
        "prompt4gram_not_above_strongest_control": bd_masked[
            "mean_pairwise_4gram_jaccard"
        ]
        <= min(
            diag_masked["mean_pairwise_4gram_jaccard"],
            rwkv_masked["mean_pairwise_4gram_jaccard"],
        ),
        "unique_not_below_strongest_control": bd_masked[
            "mean_unique_character_ratio"
        ]
        >= max(
            diag_masked["mean_unique_character_ratio"],
            rwkv_masked["mean_unique_character_ratio"],
        ),
        "valid_not_below_strongest_control": bd_raw[
            "mean_valid_character_ratio"
        ]
        >= max(
            diag_raw["mean_valid_character_ratio"],
            rwkv_raw["mean_valid_character_ratio"],
        ),
    }
    passed = all(checks.values())
    return {
        "decision": (
            "PASS_AUTHORIZE_GLIM78_FIVE_SEEDS"
            if passed
            else "STOP_BDLRU4_FAMILY_NO_NUMERIC_REPAIR"
        ),
        "authorize_glim78": passed,
        "family_closed": not passed,
        "checks": checks,
        "raw_audit_deltas_bd_minus_controls": {
            "discovery_vs_diag": bd["discovery_bpc"]
            - diag["discovery_bpc"],
            "discovery_vs_rwkv": bd["discovery_bpc"]
            - rwkv["discovery_bpc"],
            "unseen_vs_diag": bd["discovery_unseen_bpc"]
            - diag["discovery_unseen_bpc"],
            "unseen_vs_rwkv": bd["discovery_unseen_bpc"]
            - rwkv["discovery_unseen_bpc"],
            "absolute_shuffle_unseen_gap": bd_shuffle[
                "discovery_unseen_bpc"
            ]
            - bd["discovery_unseen_bpc"],
            "masked_repetition_vs_best_control": bd_masked[
                "mean_trigram_repetition_rate"
            ]
            - min(
                diag_masked["mean_trigram_repetition_rate"],
                rwkv_masked["mean_trigram_repetition_rate"],
            ),
            "masked_jaccard_vs_best_control": bd_masked[
                "mean_pairwise_4gram_jaccard"
            ]
            - min(
                diag_masked["mean_pairwise_4gram_jaccard"],
                rwkv_masked["mean_pairwise_4gram_jaccard"],
            ),
            "masked_unique_vs_best_control": bd_masked[
                "mean_unique_character_ratio"
            ]
            - max(
                diag_masked["mean_unique_character_ratio"],
                rwkv_masked["mean_unique_character_ratio"],
            ),
            "raw_valid_vs_best_control": bd_raw["mean_valid_character_ratio"]
            - max(
                diag_raw["mean_valid_character_ratio"],
                rwkv_raw["mean_valid_character_ratio"],
            ),
        },
    }


def sanitize_preflight_rows(rows: list[dict]) -> list[dict]:
    sanitized = []
    for row in rows:
        direct = row.get("direct_activation", {})
        sanitized.append(
            {
                "seed": row.get("seed"),
                "arm": row.get("arm"),
                "condition": row.get("condition"),
                "parameters_total": row.get("parameters_total"),
                "parameters_backbone": row.get("parameters_backbone"),
                "initial_trainable_state_sha256": row.get(
                    "initial_trainable_state_sha256"
                ),
                "direct_activation_gate_pass": row.get(
                    "direct_activation_gate_pass"
                ),
                "direct_raw_receipt": {
                    "finite": direct.get("finite"),
                    "input_dtype": direct.get("input_dtype"),
                    "frame_width": direct.get("frame_width"),
                    "bdlru_schema_sha256": structure_schema_sha256(
                        direct.get("bdlru", {})
                    ),
                    "numeric_values_redacted": True,
                },
                "one_step_training_completed": (row.get("training") or {}).get(
                    "steps"
                )
                == 1,
                "trained_collapse_schema_sha256": structure_schema_sha256(
                    row.get("trained_bd_diag_collapse")
                ),
                "discovery_scorer_completed": bool(
                    row.get("discovery_tokens", 0) > 0
                ),
                "discovery_unseen_scorer_completed": bool(
                    row.get("discovery_unseen_tokens", 0) > 0
                ),
                "output_contract_pass": output_contract_pass(row),
                "bpc_loss_output_and_decision_values_redacted": True,
            }
        )
    return sanitized


def preflight_dry_judge_receipt(rows: list[dict]) -> dict:
    judgment = judge(rows)
    return {
        "actual_type_judge_path_completed": set(judgment.get("checks", {}))
        == EXPECTED_JUDGE_CHECKS,
        "judge_schema_sha256": structure_schema_sha256(judgment),
        "arm_schema_sha256": structure_schema_sha256(rows),
        "registered_check_names": sorted(EXPECTED_JUDGE_CHECKS),
        "performance_interpretation_forbidden": True,
        "decision_and_numeric_values_redacted": True,
    }


def manual_bd4_reference(
    module: BDLRU4TimeMixing,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent, deliberately scalar-indexed 4x4 recurrence reference."""

    if module.mode != "bd4":
        raise ValueError("manual reference only implements bd4")
    state = torch.zeros(
        x.shape[0],
        BLOCK_COUNT,
        BLOCK_SIZE,
        dtype=x.dtype,
        device=x.device,
    )
    outputs = []
    states = []
    for time_index in range(x.shape[1]):
        x_t = x[:, time_index]
        value = F.linear(
            x_t, module.value.weight, module.value.bias
        ).view(-1, BLOCK_COUNT, BLOCK_SIZE)
        logits = F.linear(
            x_t, module.gate.weight, module.gate.bias
        ).view(-1, BLOCK_COUNT, BLOCK_SIZE, BD_GATE_CHOICES)
        probabilities = torch.softmax(logits, dim=-1)
        blocks = []
        for block_index in range(BLOCK_COUNT):
            rows = []
            for row_index in range(BLOCK_SIZE):
                terms = [
                    probabilities[
                        :, block_index, row_index, source_index + 1
                    ]
                    * state[:, block_index, source_index]
                    for source_index in range(BLOCK_SIZE)
                ]
                recurrent = terms[0] + terms[1] + terms[2] + terms[3]
                rows.append(
                    recurrent
                    + probabilities[:, block_index, row_index, 0]
                    * value[:, block_index, row_index]
                )
            blocks.append(torch.stack(rows, dim=-1))
        state = torch.stack(blocks, dim=1)
        output = F.linear(state.flatten(1), module.output.weight, None)
        states.append(state)
        outputs.append(output)
    return (
        torch.stack(outputs, dim=1),
        state,
        torch.stack(states, dim=1),
    )


def explicit_step_path(
    module: BDLRU4TimeMixing,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    state = torch.zeros(
        x.shape[0],
        BLOCK_COUNT,
        BLOCK_SIZE,
        dtype=x.dtype,
        device=x.device,
    )
    outputs = []
    states = []
    for index in range(x.shape[1]):
        output, state, _, _ = module.step(x[:, index], state)
        outputs.append(output)
        states.append(state)
    return torch.stack(outputs, dim=1), state, torch.stack(states, dim=1)


def full_path_with_all_states(
    module: BDLRU4TimeMixing,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    output, final_state = module.forward_with_state(
        x, collect_diagnostics=True
    )
    return output, final_state, module.last_diagnostics["states"]


def maximum_parameter_difference(
    left: nn.Module, right: nn.Module
) -> float:
    right_parameters = dict(right.named_parameters())
    errors = [
        float((parameter - right_parameters[name]).abs().max())
        for name, parameter in left.named_parameters()
    ]
    return max(errors, default=0.0)


def maximum_gradient_difference(left: nn.Module, right: nn.Module) -> float:
    right_parameters = dict(right.named_parameters())
    errors = []
    for name, parameter in left.named_parameters():
        other = right_parameters[name]
        if parameter.grad is None or other.grad is None:
            if parameter.grad is not None or other.grad is not None:
                return float("inf")
            continue
        errors.append(float((parameter.grad - other.grad).abs().max()))
    return max(errors, default=0.0)


def _long_float32_equivalence() -> dict:
    torch.manual_seed(77_128)
    authority = BDLRU4TimeMixing("bd4").float()
    step_model = copy.deepcopy(authority)
    manual_model = copy.deepcopy(authority)
    x = torch.randn(base.BATCH_SIZE, base.SEQ_LEN, base.HIDDEN)
    full_output, full_final, full_states = full_path_with_all_states(authority, x)
    step_output, step_final, step_states = explicit_step_path(step_model, x)
    manual_output, manual_final, manual_states = manual_bd4_reference(
        manual_model, x
    )
    return {
        "shape": {
            "batch": base.BATCH_SIZE,
            "length": base.SEQ_LEN,
            "hidden": base.HIDDEN,
            "state": STATE_WIDTH,
        },
        "full_vs_step_output_max_abs": float(
            (full_output - step_output).abs().max()
        ),
        "full_vs_step_all_states_max_abs": float(
            (full_states - step_states).abs().max()
        ),
        "full_vs_step_final_state_max_abs": float(
            (full_final - step_final).abs().max()
        ),
        "full_vs_manual_output_max_abs": float(
            (full_output - manual_output).abs().max()
        ),
        "full_vs_manual_all_states_max_abs": float(
            (full_states - manual_states).abs().max()
        ),
        "full_vs_manual_final_state_max_abs": float(
            (full_final - manual_final).abs().max()
        ),
        "registered_atol": 2e-6,
        "rtol_used": False,
        "all_finite": bool(
            torch.isfinite(full_output).all().item()
            and torch.isfinite(full_states).all().item()
            and torch.isfinite(manual_output).all().item()
            and torch.isfinite(manual_states).all().item()
        ),
    }


def _small_float64_optimizer_equivalence() -> dict:
    torch.manual_seed(77_064)
    full_model = BDLRU4TimeMixing("bd4").double()
    step_model = copy.deepcopy(full_model)
    manual_model = copy.deepcopy(full_model)
    models = (full_model, step_model, manual_model)
    paths = (full_path_with_all_states, explicit_step_path, manual_bd4_reference)
    x_values = torch.randn(2, 5, base.HIDDEN, dtype=torch.float64)
    target = torch.randn(2, 5, base.HIDDEN, dtype=torch.float64)
    outputs = []
    states = []
    losses = []
    optimizers = [
        torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        for model in models
    ]
    for model, path, optimizer in zip(models, paths, optimizers):
        optimizer.zero_grad(set_to_none=True)
        output, final_state, all_states = path(model, x_values.clone())
        # All three final-state returns are differentiable.  The full path's
        # stored diagnostic trajectory is intentionally detached in ordinary
        # runs, so it is compared numerically but never used as a gradient term.
        loss = F.mse_loss(output, target) + 0.01 * final_state.square().mean()
        loss.backward()
        outputs.append(output.detach())
        states.append(all_states.detach())
        losses.append(float(loss.detach()))
    gradient_step_error = maximum_gradient_difference(full_model, step_model)
    gradient_manual_error = maximum_gradient_difference(full_model, manual_model)
    for optimizer in optimizers:
        optimizer.step()
    return {
        "full_vs_step_forward_max_abs": float(
            (outputs[0] - outputs[1]).abs().max()
        ),
        "full_vs_manual_forward_max_abs": float(
            (outputs[0] - outputs[2]).abs().max()
        ),
        "full_vs_step_state_max_abs": float(
            (states[0] - states[1]).abs().max()
        ),
        "full_vs_manual_state_max_abs": float(
            (states[0] - states[2]).abs().max()
        ),
        "full_vs_step_loss_abs": abs(losses[0] - losses[1]),
        "full_vs_manual_loss_abs": abs(losses[0] - losses[2]),
        "full_vs_step_all_gradient_max_abs": gradient_step_error,
        "full_vs_manual_all_gradient_max_abs": gradient_manual_error,
        "full_vs_step_adamw_parameter_max_abs": maximum_parameter_difference(
            full_model, step_model
        ),
        "full_vs_manual_adamw_parameter_max_abs": maximum_parameter_difference(
            full_model, manual_model
        ),
        "forward_atol": CORE_FORWARD_ATOL,
        "loss_atol": CORE_LOSS_ATOL,
        "gradient_atol": CORE_GRADIENT_ATOL,
        "adamw_atol": CORE_STEP_ATOL,
        "rtol_used": False,
        "all_finite": all(
            torch.isfinite(parameter).all().item()
            for model in models
            for parameter in model.parameters()
        ),
    }


def _stability_and_block_fixture() -> dict:
    torch.manual_seed(77_404)
    module = BDLRU4TimeMixing("bd4").double()
    x = torch.randn(3, 11, base.HIDDEN, dtype=torch.float64)
    state = torch.zeros(3, BLOCK_COUNT, BLOCK_SIZE, dtype=torch.float64)
    bound = 0.0
    maximum_bound_excess = -float("inf")
    maximum_row_sum_error = 0.0
    sample_probabilities = None
    for index in range(x.shape[1]):
        _, state, probabilities, value = module.step(x[:, index], state)
        bound = max(bound, float(value.abs().max()))
        maximum_bound_excess = max(
            maximum_bound_excess, float(state.abs().max()) - bound
        )
        maximum_row_sum_error = max(
            maximum_row_sum_error,
            float((probabilities.sum(-1) - 1.0).abs().max()),
        )
        sample_probabilities = probabilities
    assert sample_probabilities is not None
    state_weights = sample_probabilities[..., 1:]
    full_matrix = torch.zeros(
        state_weights.shape[0], STATE_WIDTH, STATE_WIDTH, dtype=torch.float64
    )
    for block_index in range(BLOCK_COUNT):
        start = block_index * BLOCK_SIZE
        full_matrix[:, start : start + BLOCK_SIZE, start : start + BLOCK_SIZE] = (
            state_weights[:, block_index]
        )
    block_labels = torch.arange(STATE_WIDTH) // BLOCK_SIZE
    outside = block_labels[:, None] != block_labels[None, :]
    uniform = torch.full(
        (1, 1, BLOCK_COUNT, BLOCK_SIZE, BD_GATE_CHOICES),
        1.0 / BD_GATE_CHOICES,
        dtype=torch.float64,
    )
    uniform_mass = float(_offdiagonal_probability_mass(uniform))
    boundary = torch.tensor(
        [1e-5, 1e-5 + 1e-12], dtype=torch.float64
    )
    return {
        "maximum_row_sum_abs_error": maximum_row_sum_error,
        "maximum_infinity_bound_excess": maximum_bound_excess,
        "maximum_cross_block_transition_abs": float(
            full_matrix[:, outside].abs().max()
        ),
        "uniform_five_way_offdiagonal_mass": uniform_mass,
        "uniform_expected_offdiagonal_mass": 3.0 / 5.0,
        "ablation_boundary_changed": (
            boundary > ABLATION_DIFFERENCE_ATOL
        ).tolist(),
        "ablation_absolute_threshold": ABLATION_DIFFERENCE_ATOL,
        "ablation_rtol_used": False,
    }


def _branch_gradient_fixture() -> dict:
    rows = {}
    for mode in ("bd4", "diag_capacity"):
        torch.manual_seed(77_808)
        module = BDLRU4TimeMixing(mode)
        x = torch.randn(2, 9, base.HIDDEN)
        output, _ = module.forward_with_state(x, collect_diagnostics=True)
        output.square().mean().backward()
        row = {
            "gate_grad_norm": gradient_norm(module.gate.parameters()),
            "value_grad_norm": gradient_norm(module.value.parameters()),
            "output_grad_norm": gradient_norm(module.output.parameters()),
            "row_sum_error": float(
                (
                    module.last_diagnostics["probabilities"].sum(-1) - 1.0
                ).abs().max()
            ),
        }
        if mode == "bd4":
            row["offdiagonal_gate_weight_grad_norm"] = (
                _offdiagonal_gate_gradient_norm(module)
            )
            row["offdiagonal_probability_mass_mean"] = float(
                _offdiagonal_probability_mass(
                    module.last_diagnostics["probabilities"]
                )
            )
        else:
            assert module.capacity_mlp is not None
            row["capacity_mlp_grad_norm"] = gradient_norm(
                module.capacity_mlp.parameters()
            )
        rows[mode] = row
    return rows


def _synthetic_output(
    repetition: float,
    overlap: float,
    unique: float,
    raw_valid: float,
) -> dict:
    masked_summary = {
        "mean_trigram_repetition_rate": repetition,
        "mean_pairwise_4gram_jaccard": overlap,
        "mean_unique_character_ratio": unique,
        "mean_valid_character_ratio": 1.0,
    }
    raw_summary = {
        "mean_trigram_repetition_rate": repetition,
        "mean_pairwise_4gram_jaccard": overlap,
        "mean_unique_character_ratio": unique,
        "mean_valid_character_ratio": raw_valid,
    }
    return {
        "raw_greedy": raw_summary,
        "reserved_row_excluded_greedy": masked_summary,
    }


def _synthetic_direct(arm: str) -> dict:
    direct: dict = {
        "finite": True,
        "input_dtype": "torch.int64",
        "frame_width": 58,
        "backbone_grad_norm": 1.0,
    }
    if arm != "rwkv":
        layer = {
            "row_sum_max_abs_error": 0.0,
            "state_finite": True,
            "output_finite": True,
            "gate_weight_grad_norm": 1.0,
            "value_grad_norm": 1.0,
            "output_grad_norm": 1.0,
        }
        if arm == "bd4":
            layer["offdiagonal_probability_mass_mean"] = 0.6
            layer["offdiagonal_gate_weight_grad_norm"] = 1.0
        else:
            layer["capacity_mlp_grad_norm"] = 1.0
        direct["bdlru"] = {"mode": arm, "layers": [layer, copy.deepcopy(layer)]}
    return direct


def _synthetic_judge_rows() -> list[dict]:
    rows = []
    for arm in ARMS:
        for condition in CONDITIONS:
            row = {
                "arm": arm,
                "condition": condition,
                "direct_activation": _synthetic_direct(arm),
                "direct_activation_gate_pass": True,
                "train_gate_bpc_improvement": 0.10,
                "learning_gate_pass": True,
                "trained_bd_diag_collapse": (
                    {
                        "finite": True,
                        "absolute_token_threshold": 1e-5,
                        "relative_tolerance_used": False,
                        "state_difference_token_rate": 0.50,
                        "logit_difference_token_rate": 0.50,
                    }
                    if arm == "bd4"
                    else None
                ),
                "discovery_bpc": {"bd4": 1.00, "diag_capacity": 1.03, "rwkv": 1.04}[arm],
                "discovery_unseen_bpc": {
                    "bd4": 1.00 if condition == "true" else 1.03,
                    "diag_capacity": 1.03,
                    "rwkv": 1.04,
                }[arm],
                "output": (
                    _synthetic_output(
                        0.10 if arm == "bd4" else 0.20,
                        0.10 if arm == "bd4" else 0.20,
                        0.40 if arm == "bd4" else 0.30,
                        0.95 if arm == "bd4" else 0.90,
                    )
                    if condition == "true"
                    else None
                ),
            }
            rows.append(row)
    return rows


def _judge_counterexample_contract() -> dict:
    fixtures: dict[str, list[dict]] = {}
    base_rows = _synthetic_judge_rows()

    rows = copy.deepcopy(base_rows)
    rows[0]["learning_gate_pass"] = False
    fixtures["all_direct_and_learning_gates"] = rows

    changes = {
        "discovery_better_than_diag_by_0.02": (
            "diag_capacity", "true", "discovery_bpc", 1.01
        ),
        "discovery_better_than_rwkv_by_0.02": (
            "rwkv", "true", "discovery_bpc", 1.01
        ),
        "unseen_better_than_diag_by_0.02": (
            "diag_capacity", "true", "discovery_unseen_bpc", 1.01
        ),
        "unseen_better_than_rwkv_by_0.02": (
            "rwkv", "true", "discovery_unseen_bpc", 1.01
        ),
        "bd_absolute_shuffle_unseen_gap_at_least_0.02": (
            "bd4", "shuffle", "discovery_unseen_bpc", 1.01
        ),
    }
    for check, (arm, condition, field, value) in changes.items():
        rows = copy.deepcopy(base_rows)
        next(
            row
            for row in rows
            if row["arm"] == arm and row["condition"] == condition
        )[field] = value
        fixtures[check] = rows

    output_changes = {
        "repetition_not_above_strongest_control": (
            "reserved_row_excluded_greedy",
            "mean_trigram_repetition_rate",
            0.21,
        ),
        "prompt4gram_not_above_strongest_control": (
            "reserved_row_excluded_greedy",
            "mean_pairwise_4gram_jaccard",
            0.21,
        ),
        "unique_not_below_strongest_control": (
            "reserved_row_excluded_greedy",
            "mean_unique_character_ratio",
            0.29,
        ),
        "valid_not_below_strongest_control": (
            "raw_greedy",
            "mean_valid_character_ratio",
            0.89,
        ),
    }
    for check, (decoder, metric, value) in output_changes.items():
        rows = copy.deepcopy(base_rows)
        bd = next(
            row
            for row in rows
            if row["arm"] == "bd4" and row["condition"] == "true"
        )
        bd["output"][decoder][metric] = value
        fixtures[check] = rows
    return {
        check: judge(rows)["checks"].get(check) is False
        for check, rows in fixtures.items()
    }


def _output_contract_fixture() -> dict:
    def prompts(exclude: bool) -> list[dict]:
        return [
            {
                "prompt": prompt,
                "exclude_reserved_row": exclude,
                "generated_ids": [1 + index % 7] * OUTPUT_CHARACTERS,
            }
            for index, prompt in enumerate(PROMPTS)
        ]

    row = {
        "condition": "true",
        "output": {
            "raw_greedy": {
                "prompts": prompts(False),
                "mean_trigram_repetition_rate": 0.1,
                "mean_pairwise_4gram_jaccard": 0.1,
                "mean_unique_character_ratio": 0.5,
                "mean_valid_character_ratio": 0.9,
            },
            "reserved_row_excluded_greedy": {
                "prompts": prompts(True),
                "mean_trigram_repetition_rate": 0.1,
                "mean_pairwise_4gram_jaccard": 0.1,
                "mean_unique_character_ratio": 0.5,
                "mean_valid_character_ratio": 1.0,
            },
            "primary_output_contract": (
                "candidate-free greedy next-character output; only reserved row 0 excluded"
            ),
        },
    }
    bad = copy.deepcopy(row)
    bad["output"]["reserved_row_excluded_greedy"]["prompts"][0][
        "generated_ids"
    ][0] = 0
    return {
        "valid_passes": output_contract_pass(row),
        "masked_reserved_id_fails": not output_contract_pass(bad),
    }


def _valid_output_contract_value() -> dict:
    def rows(exclude: bool) -> list[dict]:
        return [
            {
                "prompt": prompt,
                "exclude_reserved_row": exclude,
                "generated_ids": [index + 1] * OUTPUT_CHARACTERS,
            }
            for index, prompt in enumerate(PROMPTS)
        ]

    return {
        "raw_greedy": {
            "prompts": rows(False),
            "mean_trigram_repetition_rate": 0.1,
            "mean_pairwise_4gram_jaccard": 0.1,
            "mean_unique_character_ratio": 0.5,
            "mean_valid_character_ratio": 0.9,
        },
        "reserved_row_excluded_greedy": {
            "prompts": rows(True),
            "mean_trigram_repetition_rate": 0.1,
            "mean_pairwise_4gram_jaccard": 0.1,
            "mean_unique_character_ratio": 0.5,
            "mean_valid_character_ratio": 1.0,
        },
        "primary_output_contract": (
            "candidate-free greedy next-character output; only reserved row 0 excluded"
        ),
    }


def _score_integrity_invalid_fixtures() -> dict:
    rows = [
        {
            "arm": arm,
            "condition": condition,
            "discovery_bpc": 1.0,
            "discovery_unseen_bpc": 1.1,
            "discovery_tokens": 128,
            "discovery_unseen_tokens": 32,
            "output": (
                _valid_output_contract_value() if condition == "true" else None
            ),
        }
        for arm in ARMS
        for condition in CONDITIONS
    ]

    def raises_invalid(candidate: list[dict]) -> bool:
        try:
            require_score_integrity(candidate, unseen_minimum=32)
        except RuntimeError:
            return True
        return False

    nan_bpc = copy.deepcopy(rows)
    nan_bpc[0]["discovery_bpc"] = float("nan")
    zero_tokens = copy.deepcopy(rows)
    zero_tokens[0]["discovery_tokens"] = 0
    mismatched_counts = copy.deepcopy(rows)
    mismatched_counts[0]["discovery_unseen_tokens"] = 33
    output_nan = copy.deepcopy(rows)
    output_nan[0]["output"]["raw_greedy"][
        "mean_valid_character_ratio"
    ] = float("nan")
    return {
        "valid_fixture_passes": score_integrity_contract(rows, 32)["pass"],
        "nan_bpc_raises_runtime_invalid": raises_invalid(nan_bpc),
        "zero_token_raises_runtime_invalid": raises_invalid(zero_tokens),
        "count_mismatch_raises_runtime_invalid": raises_invalid(
            mismatched_counts
        ),
        "output_nan_raises_runtime_invalid": raises_invalid(output_nan),
    }


def self_test() -> dict:
    card_sha = sha256_file(CARD_PATH)
    long_equivalence = _long_float32_equivalence()
    small_equivalence = _small_float64_optimizer_equivalence()
    stability = _stability_and_block_fixture()
    gradients = _branch_gradient_fixture()
    table = torch.zeros(2_561, base.STRUCT_DIM)
    shuffled = table.clone()
    shuffled[1, 0] = 1.0
    parameters = parameter_contract(table)
    initialization = initialization_contract(table, shuffled, SEED)
    model = build_model(table, "bd4", SEED)
    tokens = torch.randint(0, table.shape[0], (2, 7), dtype=torch.long)
    logits = model(tokens)
    pass_judgment = judge(_synthetic_judge_rows())
    counterexamples = _judge_counterexample_contract()
    output_fixture = _output_contract_fixture()
    score_integrity_fixtures = _score_integrity_invalid_fixtures()
    long_errors = [
        value
        for key, value in long_equivalence.items()
        if key.endswith("_max_abs")
    ]
    small_forward = max(
        small_equivalence["full_vs_step_forward_max_abs"],
        small_equivalence["full_vs_manual_forward_max_abs"],
        small_equivalence["full_vs_step_state_max_abs"],
        small_equivalence["full_vs_manual_state_max_abs"],
    )
    small_loss = max(
        small_equivalence["full_vs_step_loss_abs"],
        small_equivalence["full_vs_manual_loss_abs"],
    )
    small_gradient = max(
        small_equivalence["full_vs_step_all_gradient_max_abs"],
        small_equivalence["full_vs_manual_all_gradient_max_abs"],
    )
    small_step = max(
        small_equivalence["full_vs_step_adamw_parameter_max_abs"],
        small_equivalence["full_vs_manual_adamw_parameter_max_abs"],
    )
    checks = {
        "card_sha_frozen": card_sha == EXPECTED_CARD_SHA256,
        "actual_b8_t128_float32_full_step_manual_output_state_atol": max(
            long_errors
        )
        <= 2e-6,
        "actual_long_equivalence_all_finite": long_equivalence["all_finite"],
        "small_float64_forward_atol": small_forward <= CORE_FORWARD_ATOL,
        "small_float64_loss_atol": small_loss <= CORE_LOSS_ATOL,
        "small_float64_all_gradient_atol": small_gradient
        <= CORE_GRADIENT_ATOL,
        "small_float64_adamw_step_atol": small_step <= CORE_STEP_ATOL,
        "small_float64_all_finite": small_equivalence["all_finite"],
        "all_equivalence_paths_use_rtol_zero": not long_equivalence[
            "rtol_used"
        ]
        and not small_equivalence["rtol_used"],
        "row_softmax_sum_atol": stability["maximum_row_sum_abs_error"]
        <= ROW_SUM_ATOL,
        "infinity_bound_fixture": stability["maximum_infinity_bound_excess"]
        <= STATE_BOUND_ATOL,
        "cross_block_transition_exact_zero": stability[
            "maximum_cross_block_transition_abs"
        ]
        == 0.0,
        "uniform_offdiagonal_mass_is_per_row_three_fifths": abs(
            stability["uniform_five_way_offdiagonal_mass"] - 0.6
        )
        <= 1e-12,
        "ablation_boundary_is_strictly_greater_than_1e5": stability[
            "ablation_boundary_changed"
        ]
        == [False, True],
        "bd_direct_branch_gradients_live": all(
            gradients["bd4"][key] > 1e-6
            for key in (
                "gate_grad_norm",
                "value_grad_norm",
                "output_grad_norm",
                "offdiagonal_gate_weight_grad_norm",
            )
        ),
        "diag_capacity_direct_branch_gradients_live": all(
            gradients["diag_capacity"][key] > 1e-6
            for key in (
                "gate_grad_norm",
                "value_grad_norm",
                "output_grad_norm",
                "capacity_mlp_grad_norm",
            )
        ),
        "parameter_contract": parameter_contract_pass(parameters),
        "initialization_contract": initialization_contract_pass(initialization),
        "long_input_and_frame58_contract": tokens.dtype == torch.long
        and model.projection.struct_table.shape[1] == 58
        and logits.shape == (2, 7, table.shape[0]),
        "judge_pass_fixture": pass_judgment["authorize_glim78"]
        and set(pass_judgment["checks"]) == EXPECTED_JUDGE_CHECKS,
        "judge_each_registered_counterexample_fails": set(counterexamples)
        == EXPECTED_JUDGE_CHECKS
        and all(counterexamples.values()),
        "raw_and_masked_output_contract_fixture": all(output_fixture.values()),
        "score_integrity_invalid_fixtures": all(
            score_integrity_fixtures.values()
        ),
        "masked_decoder_only_excludes_reserved_row": choose_next_id(
            torch.tensor([9.0, 8.0, 7.0]), False
        )
        == 0
        and choose_next_id(torch.tensor([9.0, 8.0, 7.0]), True) == 1,
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "actual_b8_t128_float32_equivalence": long_equivalence,
        "small_float64_loss_gradient_adamw_equivalence": small_equivalence,
        "stability_and_block_fixture": stability,
        "direct_branch_gradient_fixture": gradients,
        "parameter_contract": parameters,
        "initialization_contract": initialization,
        "judge_counterexamples": counterexamples,
        "output_contract_fixture": output_fixture,
        "score_integrity_invalid_fixtures": score_integrity_fixtures,
        "card_sha256": card_sha,
    }


def _atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def _linear_starts(length: int, count: int = 64) -> list[int]:
    last_start = length - base.SEQ_LEN - 1
    if last_start < 0:
        raise RuntimeError("region is shorter than one sequence")
    return np.linspace(0, last_start, num=count, dtype=np.int64).tolist()


def _generation_characters(rows: list[dict]) -> int:
    return sum(
        len(item.get("generated_ids", []))
        for row in rows
        if row.get("output") is not None
        for decoder in ("raw_greedy", "reserved_row_excluded_greedy")
        for item in row["output"].get(decoder, {}).get("prompts", [])
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("self-test", "preflight", "run"), default="self-test"
    )
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("glim_50_finite_role_replay_2g_ep1.pt"),
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    frozen_sources = verify_frozen_sources()
    if args.mode == "self-test":
        report = self_test()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["status"] != "pass":
            raise SystemExit(3)
        return

    global ACTIVE_TIME_LIMIT_SECONDS
    ACTIVE_TIME_LIMIT_SECONDS = (
        PREFLIGHT_TIME_LIMIT_SECONDS
        if args.mode == "preflight"
        else TIME_LIMIT_SECONDS
    )
    base_time_limit_before = base.TIME_LIMIT_SECONDS
    base.TIME_LIMIT_SECONDS = ACTIVE_TIME_LIMIT_SECONDS
    global_start = time.perf_counter()
    output_path = args.output or Path(
        "GLIM_77_BDLRU4_SELECTIVE_BLOCK_MIXING_PREFLIGHT.json"
        if args.mode == "preflight"
        else "GLIM_77_BDLRU4_SELECTIVE_BLOCK_MIXING_RESULTS.json"
    )
    results: dict = {
        "experiment": EXPERIMENT,
        "mode": args.mode,
        "status": "running",
        "started_unix": time.time(),
        "performance_interpretation_forbidden": args.mode == "preflight",
        "performance_score_opened": False,
        "performance_score_first_open_unix": None,
        "gap_model_calls": 0,
        "confirmation_model_calls": 0,
        "frozen_source_hashes": frozen_sources,
        "runtime_provenance": {
            "script_path": str(SCRIPT_PATH),
            "script_sha256": sha256_file(SCRIPT_PATH),
            "python_executable": sys.executable,
            "argv": list(sys.argv),
        },
        "arms": [],
        "errors": [],
    }
    internal_rows: list[dict] = []
    trained_states: dict[
        tuple[str, str], dict[str, torch.Tensor]
    ] = {}
    score_calls: dict[str, int] = defaultdict(int)
    current_phase = "frozen_input_contract"
    current_arm: str | None = None
    current_condition: str | None = None
    try:
        data_sha = sha256_file(args.data)
        checkpoint_sha = sha256_file(args.checkpoint)
        if data_sha != EXPECTED_DATA_SHA256:
            raise RuntimeError(
                f"data SHA256 mismatch: expected={EXPECTED_DATA_SHA256} "
                f"actual={data_sha}"
            )
        if checkpoint_sha != EXPECTED_CHECKPOINT_SHA256:
            raise RuntimeError(
                "checkpoint SHA256 mismatch: "
                f"expected={EXPECTED_CHECKPOINT_SHA256} actual={checkpoint_sha}"
            )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type != "cuda":
            raise RuntimeError("GLIM77 preflight/run requires CUDA")
        torch.set_float32_matmul_precision("high")
        table, vocab_chars, checkpoint_metadata = base.load_glim_contract(
            args.checkpoint
        )
        text = base.extract_korean_text(args.data, SOURCE_CHARACTERS)
        ids = base.encode_text(text, vocab_chars)
        train_ids = ids[:TRAIN_END]
        discovery_ids = ids[TRAIN_END:DISCOVERY_END]
        gap_ids = ids[DISCOVERY_END:GAP_END]
        confirmation_ids = ids[GAP_END:CONFIRMATION_END]
        heldout = base.choose_holdouts(train_ids, discovery_ids, vocab_chars)
        heldout_tensor = torch.tensor(heldout, dtype=torch.long)
        discovery_regular, discovery_rare = base.build_eval_starts(
            discovery_ids, heldout_tensor
        )
        train_gate_starts = _linear_starts(len(train_ids))
        confirmation_rare_base_rate = raw_rare_sites(
            confirmation_ids, heldout_tensor
        )
        gap_rare_base_rate = raw_rare_sites(gap_ids, heldout_tensor)
        if len(heldout) != base.HOLDOUT_COUNT or len(heldout) != 24:
            raise RuntimeError("GLIM61P holdout count contract changed")
        if raw_rare_sites(discovery_ids, heldout_tensor) < 32:
            raise RuntimeError("discovery rare-site base rate below 32")

        shuffled_table, permutation, changed_rate = (
            base.make_frequency_matched_shuffle(
                table,
                train_ids,
                vocab_chars,
                (PREFLIGHT_SEED if args.mode == "preflight" else SEED) + 7,
            )
        )
        if changed_rate < 0.90:
            raise RuntimeError("frequency-matched shuffle changed under 90 percent")
        active_seed = PREFLIGHT_SEED if args.mode == "preflight" else SEED
        steps = 1 if args.mode == "preflight" else base.TRAIN_STEPS
        rng = np.random.default_rng(active_seed + 11)
        train_starts = rng.integers(
            0,
            len(train_ids) - base.SEQ_LEN - 1,
            size=(steps, base.BATCH_SIZE),
            dtype=np.int64,
        )
        if args.mode == "preflight":
            train_gate_starts = train_gate_starts[:2]
            discovery_regular = discovery_regular[:2]
            discovery_rare = discovery_rare[:2]
        parameters = parameter_contract(table, active_seed)
        if not parameter_contract_pass(parameters):
            raise RuntimeError(f"parameter contract failed: {parameters}")
        initialization = initialization_contract(
            table, shuffled_table, active_seed
        )
        if not initialization_contract_pass(initialization):
            raise RuntimeError(
                f"initialization contract failed: {initialization}"
            )
        tables = {"true": table, "shuffle": shuffled_table}
        rare_start_sha = sha256_bytes(
            np.asarray(discovery_rare, dtype=np.int64).tobytes()
        )
        results["contract"] = {
            "data_path": str(args.data.resolve()),
            "data_sha256": data_sha,
            "checkpoint_path": str(args.checkpoint.resolve()),
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_experiment": checkpoint_metadata.get("experiment_name"),
            "source_characters": SOURCE_CHARACTERS,
            "sequence_length": base.SEQ_LEN,
            "batch_size": base.BATCH_SIZE,
            "steps_per_arm": steps,
            "registered_steps_per_arm": base.TRAIN_STEPS,
            "learning_rate": base.LEARNING_RATE,
            "weight_decay": base.WEIGHT_DECAY,
            "active_seed": active_seed,
            "official_seed": SEED,
            "preflight_seed": PREFLIGHT_SEED,
            "arms": list(ARMS),
            "conditions": list(CONDITIONS),
            "frame_width": int(table.shape[1]),
            "vocab_size": len(vocab_chars) + 1,
            "slices": slice_contract(text, ids),
            "heldout_contract": {
                "authority": (
                    "GLIM61P choose_holdouts/make_batch/make_eval_batch/"
                    "build_eval_starts"
                ),
                "selection_order": (
                    "Hangul train>=20 discovery>=3 sorted by "
                    "(train_count,-discovery_count,token_id), first 24"
                ),
                "ids": heldout,
                "ids_sha256": sha256_bytes(
                    np.asarray(heldout, dtype=np.int64).tobytes()
                ),
                "count": len(heldout),
                "discovery_raw_rare_sites": raw_rare_sites(
                    discovery_ids, heldout_tensor
                ),
                "discovery_rare_start_count": len(discovery_rare),
                "discovery_rare_starts_sha256": rare_start_sha,
                "same_for_true_and_shuffle": True,
                "post_score_selection_count": 0,
            },
            "gap_hash_and_base_rate_only": {
                "rare_raw_sites": gap_rare_base_rate,
                "model_calls": 0,
            },
            "confirmation_hash_and_base_rate_only": {
                "rare_raw_sites": confirmation_rare_base_rate,
                "model_calls": 0,
            },
            "shuffle_changed_used_row_rate": changed_rate,
            "shuffle_permutation_sha256": sha256_bytes(
                permutation.numpy().tobytes()
            ),
            "train_starts_sha256": sha256_bytes(train_starts.tobytes()),
            "train_gate_starts_sha256": sha256_bytes(
                np.asarray(train_gate_starts, dtype=np.int64).tobytes()
            ),
            "parameter_contract": parameters,
            "initialization_contract": initialization,
            "prompts": list(PROMPTS),
            "output_characters_per_prompt_per_decoder": OUTPUT_CHARACTERS,
            "output_decoders": ["raw_greedy", "reserved_row_excluded_greedy"],
        }
        results["environment"] = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(device),
        }

        current_phase = "direct_and_training_gates"
        for arm_name in ARMS:
            current_arm = arm_name
            for condition in CONDITIONS:
                current_condition = condition
                try:
                    row, state = run_training_arm(
                        arm_name,
                        condition,
                        active_seed,
                        tables[condition],
                        train_ids,
                        train_starts,
                        train_gate_starts,
                        heldout_tensor,
                        device,
                        steps,
                        global_start,
                        score_calls,
                    )
                except DirectGateFailure as exc:
                    if exc.payload is not None:
                        internal_rows.append(exc.payload)
                    raise
                internal_rows.append(row)
                trained_states[(arm_name, condition)] = state

        initial_hashes_ok = all(
            next(
                row["initial_trainable_state_sha256"]
                for row in internal_rows
                if row["arm"] == arm and row["condition"] == "true"
            )
            == next(
                row["initial_trainable_state_sha256"]
                for row in internal_rows
                if row["arm"] == arm and row["condition"] == "shuffle"
            )
            for arm in ARMS
        )
        if not initial_hashes_ok:
            raise RuntimeError("true/shuffle initial trainable state SHA mismatch")

        if args.mode == "run":
            exact_six_tuples = len(internal_rows) == 6 and len(
                {(row["arm"], row["condition"]) for row in internal_rows}
            ) == 6
            if not exact_six_tuples:
                raise RuntimeError(
                    "six exact unique arm/condition rows missing before score open"
                )
            direct_failures = [
                row
                for row in internal_rows
                if not row["direct_activation_gate_pass"]
            ]
            if direct_failures:
                raise DirectGateFailure(
                    "raw direct gate recheck failed before discovery open",
                    payload=direct_failures[0],
                )
            learning_failures = [
                row for row in internal_rows if not raw_direct_and_learning_pass(row)
            ]
            if learning_failures:
                row = learning_failures[0]
                raise LearningGateFailure(
                    "60-step train/collapse gate failed before discovery open: "
                    f"{row['arm']}/{row['condition']}"
                )
            if not parameter_contract_pass(parameter_contract(table, active_seed)):
                raise RuntimeError("parameter contract recheck failed")
            if score_calls["gap"] != 0 or score_calls["confirmation"] != 0:
                raise RuntimeError(
                    "gap/confirmation model-call counter nonzero before score open"
                )
            results["score_open_gate_receipt"] = {
                "six_unique_arm_condition_rows": exact_six_tuples,
                "all_raw_direct_and_learning_gates": all(
                    raw_direct_and_learning_pass(row) for row in internal_rows
                ),
                "true_shuffle_initial_trainable_state_sha_exact": initial_hashes_ok,
                "parameter_contract_rechecked": True,
                "gap_model_calls_before_open": score_calls["gap"],
                "confirmation_model_calls_before_open": score_calls[
                    "confirmation"
                ],
            }
            results["performance_score_opened"] = True
            results["performance_score_first_open_unix"] = time.time()
            current_phase = "discovery_scoring"
            current_arm = current_condition = None
            open_discovery_scoring(
                internal_rows,
                trained_states,
                tables,
                active_seed,
                discovery_ids,
                discovery_regular,
                discovery_rare,
                heldout_tensor,
                vocab_chars,
                device,
                global_start,
                score_calls,
            )
            results["score_integrity_receipt"] = require_score_integrity(
                internal_rows, unseen_minimum=32
            )
            results["arms"] = internal_rows
            results["judgment"] = judge(internal_rows)
            results["status"] = "complete"
        else:
            current_phase = "preflight_discovery_surrogate"
            current_arm = current_condition = None
            open_discovery_scoring(
                internal_rows,
                trained_states,
                tables,
                active_seed,
                discovery_ids,
                discovery_regular,
                discovery_rare,
                heldout_tensor,
                vocab_chars,
                device,
                global_start,
                score_calls,
            )
            surrogate_integrity = require_score_integrity(
                internal_rows, unseen_minimum=1
            )
            dry_receipt = preflight_dry_judge_receipt(internal_rows)
            sanitized = sanitize_preflight_rows(internal_rows)
            preflight_checks = {
                "six_actual_type_arms_completed": len(sanitized) == 6,
                "all_direct_gates_pass": all(
                    row["direct_activation_gate_pass"] for row in sanitized
                ),
                "all_one_step_training_completed": all(
                    row["one_step_training_completed"] for row in sanitized
                ),
                "discovery_surrogate_scorers_completed": all(
                    row["discovery_scorer_completed"]
                    and row["discovery_unseen_scorer_completed"]
                    for row in sanitized
                ),
                "raw_and_masked_output_contracts": all(
                    row["output_contract_pass"] for row in sanitized
                ),
                "judge_schema_path_completed": dry_receipt[
                    "actual_type_judge_path_completed"
                ],
                "discovery_surrogate_score_integrity": surrogate_integrity[
                    "pass"
                ],
                "parameter_contract": parameter_contract_pass(parameters),
                "initialization_contract": initialization_contract_pass(
                    initialization
                ),
                "true_shuffle_initial_trainable_state_sha_exact": initial_hashes_ok,
                "performance_score_remained_unopened": not results[
                    "performance_score_opened"
                ],
                "gap_model_calls_zero": score_calls["gap"] == 0,
                "confirmation_model_calls_zero": score_calls["confirmation"] == 0,
            }
            results["arms"] = sanitized
            results["preflight_dry_judge_receipt"] = dry_receipt
            results["preflight_checks"] = preflight_checks
            if not all(preflight_checks.values()):
                raise RuntimeError("preflight contract failed")
            results["status"] = "complete"
    except Exception as exc:
        if args.mode == "preflight":
            classification = (
                "budget_limited_no_verdict"
                if isinstance(exc, TimeoutError)
                else "preflight_blocked_no_verdict"
            )
        elif isinstance(exc, DirectGateFailure):
            classification = "valid_direct_gate_fail_close_family"
        elif isinstance(exc, LearningGateFailure):
            classification = "valid_learning_gate_fail_close_family"
        elif isinstance(exc, TimeoutError):
            classification = "budget_limited_no_verdict"
        else:
            classification = "invalid_no_verdict"
        if isinstance(exc, DirectGateFailure) and exc.payload is not None:
            if not any(
                row.get("arm") == exc.payload.get("arm")
                and row.get("condition") == exc.payload.get("condition")
                for row in internal_rows
            ):
                internal_rows.append(exc.payload)
        results["errors"].append(
            {
                "phase": current_phase,
                "arm": current_arm,
                "condition": current_condition,
                "type": type(exc).__name__,
                "message": str(exc),
                "classification": classification,
            }
        )
        results["status"] = classification
        results["judgment"] = {
            "decision": classification.upper(),
            "authorize_glim78": False,
            "family_closed": args.mode == "run"
            and classification
            in {
                "valid_direct_gate_fail_close_family",
                "valid_learning_gate_fail_close_family",
            },
            "performance_score_opened": results["performance_score_opened"],
        }
        results["arms"] = (
            sanitize_preflight_rows(internal_rows)
            if args.mode == "preflight"
            else internal_rows
        )
    finally:
        base.TIME_LIMIT_SECONDS = base_time_limit_before

    elapsed = time.perf_counter() - global_start
    training_characters = sum(
        int(row.get("training", {}).get("characters", 0))
        for row in internal_rows
        if isinstance(row.get("training"), dict)
    )
    evaluation_characters = sum(
        int(row.get("initial_train_gate_tokens", 0))
        + int(row.get("final_train_gate_tokens", 0))
        + int(row.get("discovery_tokens", 0))
        + int(row.get("discovery_unseen_tokens", 0))
        for row in internal_rows
    )
    peak_gpu_bytes = max(
        (
            int(row.get("training", {}).get("gpu_peak_bytes", 0))
            for row in internal_rows
            if isinstance(row.get("training"), dict)
        ),
        default=0,
    )
    results["gap_model_calls"] = score_calls["gap"]
    results["confirmation_model_calls"] = score_calls["confirmation"]
    results["model_score_calls"] = dict(score_calls)
    results["elapsed_seconds"] = elapsed
    results["finished_unix"] = time.time()
    results["cost_ledger"] = {
        "wall_clock_seconds": elapsed,
        "training_characters": training_characters,
        "evaluation_characters": evaluation_characters,
        "generation_characters_internal": _generation_characters(internal_rows),
        "actual_model_score_calls": sum(score_calls.values()),
        "model_score_calls_by_region": dict(score_calls),
        "gap_model_calls": score_calls["gap"],
        "confirmation_model_calls": score_calls["confirmation"],
        "training_characters_per_wall_second": training_characters
        / max(elapsed, 1e-9),
        "gpu_peak_bytes": peak_gpu_bytes,
        "hardware": results.get("environment", {}).get("device"),
        "completion_status": results["status"],
        "registered_verdict": results.get("judgment", {}).get("decision"),
        "stop_reason": results["status"],
        "argv": list(sys.argv),
        "agents_total_in_branch": "not exposed to experiment process",
        "tool_calls_inside_experiment": 0,
        "llm_token_counts": "not exposed to experiment process",
        "external_pretrained_model_calls": 0,
        "classification": "감사등급1 한씨앗 직접판",
    }
    _atomic_write_json(output_path, results)
    print(f"[WROTE] {output_path.resolve()}", flush=True)
    printable = (
        results.get("preflight_checks")
        if args.mode == "preflight"
        else results.get("judgment")
    )
    print(json.dumps(printable, ensure_ascii=False, indent=2), flush=True)
    if results["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
