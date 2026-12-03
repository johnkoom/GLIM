#!/usr/bin/env python3
"""GLIM78: one-seed GDN2 separate erase/write direct probe.

Construction runs only the CPU self-test. CUDA preflight and run are explicit
commands and are never invoked by artifact construction.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import itertools
import json
import math
import platform
import statistics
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
import GLIM_77_BDLRU4_SELECTIVE_BLOCK_MIXING as harness77


EXPERIMENT = "GLIM_78_GDN2_SEPARATE_ERASE_WRITE"
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name("GLIM_78_GDN2_SEPARATE_ERASE_WRITE_CARD.md")
EXPECTED_CARD_SHA256 = (
    "4c18b184a85b229dcd96405f2f1d78584ef762fb8b7e27ec408a8a69a98cb6b0"
)
UPSTREAM_SOURCE_HASHES = {
    "GLIM_61P_BACKBONE_TOURNAMENT.py": (
        "974b76d5d3efce10985931098dab35eea8d48dc91d58b3f29838a6153efc6236"
    ),
    "GLIM_77_BDLRU4_SELECTIVE_BLOCK_MIXING.py": (
        "c144e4a8cc0b1e9141432f9ae6a9f2724e0dab14a37ea9cd6d153a8d8a1c6c02"
    ),
    "GLIM_77_BDLRU4_SELECTIVE_BLOCK_MIXING_CARD.md": (
        "8be74f44818b9adec6ebf356a8229f0ccd12f762ad2a6e06da3580cf5f90a8cf"
    ),
}
EXPECTED_DATA_SHA256 = (
    "b24d2f1fcab24536774606f0f6b198aec647561e72f36cfbfdf7968d5b245737"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3"
)

ARMS = ("gdn2", "mean_tied", "rwkv")
CONDITIONS = ("true", "shuffle")
SEED = 78_001
PREFLIGHT_SEED = 78_999
SOURCE_CHARACTERS = 600_000
TRAIN_END = 450_000
DISCOVERY_END = 500_000
GAP_END = 550_000
CONFIRMATION_END = 600_000
RUN_TIME_LIMIT_SECONDS = 600.0
PREFLIGHT_TIME_LIMIT_SECONDS = 180.0
ACTIVE_TIME_LIMIT_SECONDS = RUN_TIME_LIMIT_SECONDS
RUNTIME_PREDICTION_LIMIT_SECONDS = 456.0
RUNTIME_SAFETY_FACTOR = 1.35

KEY_DIM = 15
VALUE_DIM = 60
EXPAND_VALUE = 4
STATE_FLOATS_PER_LAYER = KEY_DIM * VALUE_DIM
STATE_FLOATS_TOTAL = STATE_FLOATS_PER_LAYER * base.LAYERS
OUTPUT_CHARACTERS = 48
PROMPTS = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "옛날 어느 작은 마을에",
)
PROMPTS_SHA256 = (
    "66e8588ab3e6b4e95924bbeba3dc1ac0156a7e1e97717be171938768a3d343c3"
)

LONG_FORWARD_ATOL = 2e-6
SHORT_FORWARD_ATOL = 1e-10
SHORT_LOSS_ATOL = 1e-12
SHORT_GRAD_ATOL = 1e-9
SHORT_STEP_ATOL = 1e-10
NORM_ATOL = 1e-5
REPLAY_DIFFERENCE_ATOL = 1e-5
DIRECT_GRADIENT_MINIMUM = 1e-6
EXPECTED_GDN_BODY = 224_696
EXPECTED_GDN_TOTAL = 478_969
EXPECTED_RWKV_BODY = 223_680
EXPECTED_RWKV_TOTAL = 477_953
REGISTERED_JUDGE_CHECKS = {
    "all_direct_and_learning_gates",
    "discovery_better_than_mean_tied_by_0.02",
    "discovery_better_than_rwkv_by_0.02",
    "unseen_better_than_mean_tied_by_0.02",
    "unseen_better_than_rwkv_by_0.02",
    "gdn2_absolute_shuffle_unseen_gap_at_least_0.02",
    "repetition_not_above_strongest_control",
    "prompt4gram_not_above_strongest_control",
    "unique_not_below_strongest_control",
    "valid_not_below_strongest_control",
}
REGISTERED_PREFLIGHT_CHECKS = {
    "six_actual_type_arms_completed",
    "six_direct_gates_before_discovery",
    "six_one_step_training_completed",
    "actual_full_discovery_scorers_completed",
    "raw_and_masked_output_contracts",
    "surrogate_judge_path_completed",
    "runtime_prediction_pass",
    "parameter_contract",
    "initialization_contract",
    "true_shuffle_initial_trainable_sha_exact",
    "run_score_open_recheck_path_completed",
    "performance_score_remained_unopened",
    "gap_model_calls_zero",
    "confirmation_model_calls_zero",
    "final_receipt_elapsed_within_limit",
}
REGISTERED_SCORE_INTEGRITY_CHECKS = {
    "six_exact_unique_arm_condition_rows",
    "all_discovery_bpc_values_finite",
    "regular_tokens_positive_and_exact_same",
    "unseen_tokens_meet_minimum_and_exact_same",
    "three_true_raw_masked_outputs_finite_and_contract_valid",
}
SANITIZED_PREFLIGHT_ROW_KEYS = {
    "seed",
    "arm",
    "condition",
    "parameters_total",
    "parameters_backbone",
    "initial_trainable_state_sha256",
    "direct_activation_gate_pass",
    "direct_contract_schema_sha256",
    "one_step_training_completed",
    "training_elapsed_seconds",
    "discovery_scorer_completed",
    "discovery_unseen_scorer_completed",
    "discovery_bpc",
    "discovery_unseen_bpc",
    "output",
    "output_contract_pass",
    "performance_interpretation_forbidden",
}


class DirectGateFailure(RuntimeError):
    """A valid direct-activation gate failure with an auditable partial row."""

    def __init__(self, message: str, payload: dict | None = None) -> None:
        super().__init__(message)
        self.payload = payload


class LearningGateFailure(RuntimeError):
    """A valid 60-step learning or trained replay gate failure."""


class TrainingInterrupted(RuntimeError):
    """A train loop stopped after preserving its completed raw trace."""

    def __init__(self, message: str, payload: dict, cause: Exception) -> None:
        super().__init__(message)
        self.payload = payload
        self.cause = cause


class ArmExecutionFailure(RuntimeError):
    """A non-gate arm failure carrying an auditable partial arm row."""

    def __init__(self, message: str, payload: dict, cause: Exception) -> None:
        super().__init__(message)
        self.payload = payload
        self.cause = cause


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_map_sha256(items: Iterable[tuple[str, torch.Tensor]]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(items):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def trainable_state_sha256(model: nn.Module) -> str:
    return tensor_map_sha256(model.named_parameters())


def parameter_schema_sha256(model: nn.Module) -> str:
    schema = [
        (name, str(parameter.dtype), list(parameter.shape), parameter.requires_grad)
        for name, parameter in model.named_parameters()
    ]
    return sha256_bytes(
        json.dumps(schema, ensure_ascii=False, separators=(",", ":")).encode()
    )


def verify_frozen_sources() -> dict[str, str]:
    if not CARD_PATH.is_file():
        raise RuntimeError(f"registered card missing: {CARD_PATH}")
    card_sha = sha256_file(CARD_PATH)
    if card_sha != EXPECTED_CARD_SHA256:
        raise RuntimeError(
            "registered card SHA mismatch before data/CUDA access: "
            f"expected={EXPECTED_CARD_SHA256} actual={card_sha}"
        )
    observed = {str(CARD_PATH): card_sha}
    for filename, expected in UPSTREAM_SOURCE_HASHES.items():
        path = SCRIPT_PATH.with_name(filename)
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"frozen source SHA mismatch: {filename} "
                f"expected={expected} actual={actual}"
            )
        observed[str(path)] = actual
    observed[str(SCRIPT_PATH)] = sha256_file(SCRIPT_PATH)
    return observed


def check_deadline(global_start: float, stage: str) -> None:
    elapsed = time.perf_counter() - global_start
    if elapsed > ACTIVE_TIME_LIMIT_SECONDS:
        raise TimeoutError(
            f"global {ACTIVE_TIME_LIMIT_SECONDS:.0f}s deadline at {stage}; "
            f"elapsed={elapsed:.6f}"
        )


def gradient_norm(parameters: Iterable[nn.Parameter]) -> float:
    square = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            square += float(parameter.grad.detach().float().square().sum())
    return math.sqrt(square)


def inverse_softplus(value: torch.Tensor) -> torch.Tensor:
    return value + torch.log(-torch.expm1(-value))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return x * scale * self.weight


class GDN2TimeMixing(nn.Module):
    """One-head GDN2 or mean-tied GDN2/KDA-limit recurrence."""

    def __init__(self, mode: str) -> None:
        super().__init__()
        if mode not in {"gdn2", "mean_tied"}:
            raise ValueError(mode)
        self.mode = mode
        self.q_proj = nn.Linear(base.HIDDEN, KEY_DIM, bias=False)
        self.k_proj = nn.Linear(base.HIDDEN, KEY_DIM, bias=False)
        self.v_proj = nn.Linear(base.HIDDEN, VALUE_DIM, bias=False)
        self.f_proj = nn.Sequential(
            nn.Linear(base.HIDDEN, VALUE_DIM, bias=False),
            nn.Linear(VALUE_DIM, KEY_DIM, bias=False),
        )
        self.b_proj = nn.Linear(base.HIDDEN, KEY_DIM, bias=False)
        self.w_proj = nn.Linear(base.HIDDEN, VALUE_DIM, bias=False)
        self.g_proj = nn.Sequential(
            nn.Linear(base.HIDDEN, VALUE_DIM, bias=False),
            nn.Linear(VALUE_DIM, VALUE_DIM, bias=True),
        )
        self.o_norm = RMSNorm(VALUE_DIM)
        self.o_proj = nn.Linear(VALUE_DIM, base.HIDDEN, bias=False)
        self.A_log = nn.Parameter(torch.empty(1))
        self.dt_bias = nn.Parameter(torch.empty(KEY_DIM))
        self.A_log._no_weight_decay = True  # type: ignore[attr-defined]
        self.dt_bias._no_weight_decay = True  # type: ignore[attr-defined]
        self.reset_parameters()
        self.last_diagnostics: dict[str, torch.Tensor | bool | float] = {}

    def reset_parameters(self) -> None:
        gain = 2.0**-2.5
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=gain)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        with torch.no_grad():
            self.A_log.copy_(torch.empty_like(self.A_log).uniform_(1.0, 16.0).log())
            log_dt = torch.empty_like(self.dt_bias).uniform_(
                math.log(0.001), math.log(0.1)
            )
            self.dt_bias.copy_(inverse_softplus(log_dt.exp()))
            self.o_norm.weight.fill_(1.0)

    def _project(
        self, x_t: torch.Tensor, forced_mode: str | None = None
    ) -> dict[str, torch.Tensor]:
        q_unit = F.normalize(F.silu(self.q_proj(x_t)), p=2.0, dim=-1, eps=1e-12)
        k_unit = F.normalize(F.silu(self.k_proj(x_t)), p=2.0, dim=-1, eps=1e-12)
        q = q_unit * (KEY_DIM**-0.5)
        k = k_unit
        v = F.silu(self.v_proj(x_t))
        f = self.f_proj(x_t)
        alpha = torch.exp(
            -torch.exp(self.A_log).view(1, 1)
            * F.softplus(f + self.dt_bias.view(1, KEY_DIM))
        )
        b = torch.sigmoid(self.b_proj(x_t))
        w = torch.sigmoid(self.w_proj(x_t))
        g = self.g_proj(x_t)
        active_mode = forced_mode or self.mode
        beta = torch.empty(0, dtype=x_t.dtype, device=x_t.device)
        if active_mode == "mean_tied":
            beta = 0.5 * (
                b.mean(dim=-1, keepdim=True) + w.mean(dim=-1, keepdim=True)
            )
            b_used = beta.expand_as(b)
            w_used = beta.expand_as(w)
        elif active_mode == "gdn2":
            b_used = b
            w_used = w
        else:
            raise ValueError(active_mode)
        return {
            "q_unit": q_unit,
            "k_unit": k_unit,
            "q": q,
            "k": k,
            "v": v,
            "f": f,
            "alpha": alpha,
            "b": b,
            "w": w,
            "b_used": b_used,
            "w_used": w_used,
            "beta": beta,
            "g": g,
        }

    def step(
        self,
        x_t: torch.Tensor,
        state: torch.Tensor,
        forced_mode: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if x_t.ndim != 2 or x_t.shape[-1] != base.HIDDEN:
            raise ValueError("x_t must be [B,96]")
        if state.shape != (x_t.shape[0], KEY_DIM, VALUE_DIM):
            raise ValueError("state must be [B,15,60]")
        device_type = x_t.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            work_dtype = (
                torch.float64
                if x_t.dtype == torch.float64 and self.A_log.dtype == torch.float64
                else torch.float32
            )
            x_work = x_t.to(work_dtype)
            state_work = state.to(work_dtype)
            projected = self._project(x_work, forced_mode=forced_mode)
            decayed = projected["alpha"].unsqueeze(-1) * state_work
            erase_key = projected["b_used"] * projected["k"]
            read = torch.einsum("bkv,bk->bv", decayed, erase_key)
            write = projected["w_used"] * projected["v"] - read
            next_state = decayed + projected["k"].unsqueeze(-1) * write.unsqueeze(-2)
            state_read = torch.einsum("bkv,bk->bv", next_state, projected["q"])
            output = self.o_proj(
                self.o_norm(state_read) * F.silu(projected["g"])
            )
            projected["decayed_state"] = decayed
            projected["erase_read"] = read
        return output, next_state, projected

    def forward_with_state(
        self,
        x: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        forced_mode: str | None = None,
        collect_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim != 3 or x.shape[-1] != base.HIDDEN:
            raise ValueError("x must be [B,T,96]")
        state = (
            torch.zeros(
                x.shape[0],
                KEY_DIM,
                VALUE_DIM,
                dtype=torch.float64
                if x.dtype == torch.float64 and self.A_log.dtype == torch.float64
                else torch.float32,
                device=x.device,
            )
            if initial_state is None
            else initial_state.float()
        )
        outputs: list[torch.Tensor] = []
        states: list[torch.Tensor] = []
        diagnostic_rows: dict[str, list[torch.Tensor]] = defaultdict(list)
        for index in range(x.shape[1]):
            output, state, values = self.step(
                x[:, index], state, forced_mode=forced_mode
            )
            outputs.append(output)
            states.append(state)
            if collect_diagnostics:
                for key in (
                    "q_unit",
                    "k_unit",
                    "q",
                    "k",
                    "alpha",
                    "b",
                    "w",
                    "b_used",
                    "w_used",
                    "beta",
                    "decayed_state",
                    "erase_read",
                ):
                    if values[key].numel():
                        diagnostic_rows[key].append(values[key].detach())
        result = torch.stack(outputs, dim=1)
        all_states = torch.stack(states, dim=1)
        if collect_diagnostics:
            self.last_diagnostics = {
                key: torch.stack(value, dim=1)
                for key, value in diagnostic_rows.items()
            }
            self.last_diagnostics.update(
                {
                    "all_states": all_states.detach(),
                    "output_finite": bool(torch.isfinite(result).all()),
                    "state_finite": bool(torch.isfinite(all_states).all()),
                    "state_dtype_float32": all_states.dtype == torch.float32,
                    "query_scaled_only": True,
                    "erase_after_decay": True,
                }
            )
        else:
            self.last_diagnostics = {}
        return result, state, all_states

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_state(x)[0]


class GDN2Block(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(base.HIDDEN)
        self.norm2 = nn.LayerNorm(base.HIDDEN)
        self.time_mix = GDN2TimeMixing(mode)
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
        mixed = self.time_mix.forward_with_state(
            self.norm1(x).float(),
            forced_mode=forced_mode,
            collect_diagnostics=collect_diagnostics,
        )[0]
        x = x.float() + mixed
        return x + self.channel_mix(self.norm2(x))


class GDN2Backbone(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode
        self.blocks = nn.ModuleList([GDN2Block(mode) for _ in range(base.LAYERS)])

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


class GLIM78Model(nn.Module):
    def __init__(self, table: torch.Tensor, arm_name: str) -> None:
        super().__init__()
        if arm_name not in ARMS:
            raise ValueError(arm_name)
        self.arm_name = arm_name
        self.projection = base.GLIMProjection(table)
        self.backbone: nn.Module = (
            base.RWKVBackbone()
            if arm_name == "rwkv"
            else GDN2Backbone(arm_name)
        )
        self.head = nn.Linear(base.HIDDEN, table.shape[0])
        self.float()

    def hidden(
        self,
        token_ids: torch.Tensor,
        forced_mode: str | None = None,
        collect_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=token_ids.device.type, enabled=False):
            projected = self.projection(token_ids).float()
            if isinstance(self.backbone, GDN2Backbone):
                hidden = self.backbone(
                    projected,
                    forced_mode=forced_mode,
                    collect_diagnostics=collect_diagnostics,
                )
            else:
                if forced_mode is not None:
                    raise ValueError("forced mode is only valid for GDN arms")
                hidden = self.backbone(projected).float()
        return projected, hidden

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=token_ids.device.type, enabled=False):
            return self.head(self.hidden(token_ids)[1]).float()


def _copy_glim61p_authority(
    model: GLIM78Model, table: torch.Tensor, seed: int
) -> None:
    base.seed_everything(seed)
    authority = base.TinyGLIMLM(table, "rwkv", base.XLSTM_DEFAULT_PATH)
    with torch.no_grad():
        model.projection.linear.weight.copy_(authority.projection.linear.weight)
        model.projection.linear.bias.copy_(authority.projection.linear.bias)
        model.projection.norm.weight.copy_(authority.projection.norm.weight)
        model.projection.norm.bias.copy_(authority.projection.norm.bias)
        model.head.weight.copy_(authority.head.weight)
        model.head.bias.copy_(authority.head.bias)
        if isinstance(model.backbone, base.RWKVBackbone):
            model.backbone.load_state_dict(authority.backbone.state_dict(), strict=True)
        else:
            assert isinstance(model.backbone, GDN2Backbone)
            for target, source in zip(
                model.backbone.blocks, authority.backbone.blocks, strict=True
            ):
                target.norm1.load_state_dict(source.norm1.state_dict(), strict=True)
                target.norm2.load_state_dict(source.norm2.state_dict(), strict=True)
                target.channel_mix.load_state_dict(
                    source.channel_mix.state_dict(), strict=True
                )


def build_model(table: torch.Tensor, arm_name: str, seed: int) -> GLIM78Model:
    base.seed_everything(seed)
    model = GLIM78Model(table, arm_name)
    _copy_glim61p_authority(model, table, seed)
    return model


def copy_state_to_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }


def no_weight_decay_names(model: nn.Module) -> list[str]:
    return [
        name
        for name, parameter in model.named_parameters()
        if bool(getattr(parameter, "_no_weight_decay", False))
    ]


def optimizer_groups(model: nn.Module) -> list[dict]:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for parameter in model.parameters():
        (no_decay if getattr(parameter, "_no_weight_decay", False) else decay).append(
            parameter
        )
    return [
        {"params": decay, "weight_decay": base.WEIGHT_DECAY},
        {"params": no_decay, "weight_decay": 0.0},
    ]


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
    ratio = counts["gdn2"]["total"] / counts["rwkv"]["total"]
    gdn_core = models["gdn2"].backbone.blocks[0].time_mix  # type: ignore[union-attr]
    assert isinstance(gdn_core, GDN2TimeMixing)
    projection_schema = {
        "q": [gdn_core.q_proj.in_features, gdn_core.q_proj.out_features, False],
        "k": [gdn_core.k_proj.in_features, gdn_core.k_proj.out_features, False],
        "v": [gdn_core.v_proj.in_features, gdn_core.v_proj.out_features, False],
        "f1": [gdn_core.f_proj[0].in_features, gdn_core.f_proj[0].out_features, False],
        "f2": [gdn_core.f_proj[1].in_features, gdn_core.f_proj[1].out_features, False],
        "b": [gdn_core.b_proj.in_features, gdn_core.b_proj.out_features, False],
        "w": [gdn_core.w_proj.in_features, gdn_core.w_proj.out_features, False],
        "g1": [gdn_core.g_proj[0].in_features, gdn_core.g_proj[0].out_features, False],
        "g2": [gdn_core.g_proj[1].in_features, gdn_core.g_proj[1].out_features, True],
        "o": [gdn_core.o_proj.in_features, gdn_core.o_proj.out_features, False],
        "rms_affine": int(gdn_core.o_norm.weight.numel()),
        "A_log": int(gdn_core.A_log.numel()),
        "dt_bias": int(gdn_core.dt_bias.numel()),
    }
    expected_projection_schema = {
        "q": [96, 15, False],
        "k": [96, 15, False],
        "v": [96, 60, False],
        "f1": [96, 60, False],
        "f2": [60, 15, False],
        "b": [96, 15, False],
        "w": [96, 60, False],
        "g1": [96, 60, False],
        "g2": [60, 60, True],
        "o": [60, 96, False],
        "rms_affine": 60,
        "A_log": 1,
        "dt_bias": 15,
    }
    result = {
        "counts": counts,
        "gdn_mean_tied_total_exact": counts["gdn2"]["total"]
        == counts["mean_tied"]["total"],
        "gdn_mean_tied_backbone_exact": counts["gdn2"]["backbone"]
        == counts["mean_tied"]["backbone"],
        "gdn_over_rwkv_total_ratio": ratio,
        "within_five_percent": abs(ratio - 1.0) <= 0.05,
        "expected_counts_exact": counts["gdn2"]["total"] == EXPECTED_GDN_TOTAL
        and counts["gdn2"]["backbone"] == EXPECTED_GDN_BODY
        and counts["mean_tied"]["total"] == EXPECTED_GDN_TOTAL
        and counts["mean_tied"]["backbone"] == EXPECTED_GDN_BODY
        and counts["rwkv"]["total"] == EXPECTED_RWKV_TOTAL
        and counts["rwkv"]["backbone"] == EXPECTED_RWKV_BODY,
        "key_dim": KEY_DIM,
        "value_dim": VALUE_DIM,
        "state_floats_total": STATE_FLOATS_TOTAL,
        "state_bytes_float32": STATE_FLOATS_TOTAL * 4,
        "projection_schema": projection_schema,
        "projection_schema_exact": projection_schema == expected_projection_schema,
        "time_core_parameters_per_layer": sum(
            parameter.numel() for parameter in gdn_core.parameters()
        ),
    }
    del models
    gc.collect()
    return result


def parameter_contract_pass(contract: dict) -> bool:
    return bool(
        contract["gdn_mean_tied_total_exact"]
        and contract["gdn_mean_tied_backbone_exact"]
        and contract["within_five_percent"]
        and contract["expected_counts_exact"]
        and contract["key_dim"] == 15
        and contract["value_dim"] == 60
        and contract["state_floats_total"] == 1800
        and contract["state_bytes_float32"] == 7200
        and contract["projection_schema_exact"]
        and contract["time_core_parameters_per_layer"] == 37_756
    )


def initialization_contract(
    table: torch.Tensor, shuffled_table: torch.Tensor, seed: int
) -> dict:
    models = {
        (arm, condition): build_model(
            table if condition == "true" else shuffled_table, arm, seed
        )
        for arm in ARMS
        for condition in CONDITIONS
    }
    hashes = {
        f"{arm}/{condition}": trainable_state_sha256(model)
        for (arm, condition), model in models.items()
    }
    gdn = dict(models[("gdn2", "true")].named_parameters())
    tied = dict(models[("mean_tied", "true")].named_parameters())
    tensor_equal = all(
        name in tied and torch.equal(parameter, tied[name])
        for name, parameter in gdn.items()
    ) and len(gdn) == len(tied)
    shared_names = (
        "projection.linear.weight",
        "projection.linear.bias",
        "projection.norm.weight",
        "projection.norm.bias",
        "head.weight",
        "head.bias",
    )
    shared_tensor_hashes = {
        f"{arm}/{condition}": tensor_map_sha256(
            (name, dict(model.named_parameters())[name]) for name in shared_names
        )
        for (arm, condition), model in models.items()
    }
    per_tensor_shared_exact = all(
        all(
            torch.equal(
                dict(model.named_parameters())[name],
                dict(models[("gdn2", "true")].named_parameters())[name],
            )
            for name in shared_names
        )
        for model in models.values()
    )
    common_body_names = [
        name
        for name, _ in models[("rwkv", "true")].backbone.named_parameters()
        if any(
            fragment in name
            for fragment in (".norm1.", ".norm2.", ".channel_mix.")
        )
    ]
    common_body_hashes = {
        f"{arm}/{condition}": tensor_map_sha256(
            (
                name,
                dict(model.backbone.named_parameters())[name],
            )
            for name in common_body_names
        )
        for (arm, condition), model in models.items()
    }
    common_body_per_tensor_exact = all(
        all(
            torch.equal(
                dict(model.backbone.named_parameters())[name],
                dict(
                    models[("rwkv", "true")].backbone.named_parameters()
                )[name],
            )
            for name in common_body_names
        )
        for model in models.values()
    )
    body_hashes = {
        f"{arm}/{condition}": tensor_map_sha256(
            model.backbone.named_parameters()
        )
        for (arm, condition), model in models.items()
    }
    no_decay = {
        arm: no_weight_decay_names(models[(arm, "true")]) for arm in ARMS
    }
    result = {
        "trainable_state_sha256": hashes,
        "true_shuffle_exact_by_arm": all(
            hashes[f"{arm}/true"] == hashes[f"{arm}/shuffle"] for arm in ARMS
        ),
        "gdn_mean_tied_whole_trainable_sha_exact": hashes["gdn2/true"]
        == hashes["mean_tied/true"],
        "gdn_mean_tied_all_tensors_exact": tensor_equal,
        "shared_authority_parameter_names": list(shared_names),
        "shared_authority_tensor_sha256": shared_tensor_hashes,
        "all_six_shared_per_tensor_exact": per_tensor_shared_exact,
        "common_body_authority_parameter_names": common_body_names,
        "common_body_authority_sha256": common_body_hashes,
        "all_six_common_body_per_tensor_exact": common_body_per_tensor_exact,
        "body_trainable_state_sha256": body_hashes,
        "body_true_shuffle_exact_by_arm": all(
            body_hashes[f"{arm}/true"] == body_hashes[f"{arm}/shuffle"]
            for arm in ARMS
        ),
        "no_weight_decay_parameter_names": no_decay,
        "gdn_no_decay_count": len(no_decay["gdn2"]),
        "mean_tied_no_decay_count": len(no_decay["mean_tied"]),
        "rwkv_no_decay_count": len(no_decay["rwkv"]),
        "all_parameters_float32": all(
            parameter.dtype == torch.float32
            for model in models.values()
            for parameter in model.parameters()
        ),
    }
    del models
    gc.collect()
    return result


def initialization_contract_pass(receipt: dict) -> bool:
    return bool(
        receipt["true_shuffle_exact_by_arm"]
        and receipt["body_true_shuffle_exact_by_arm"]
        and receipt["gdn_mean_tied_whole_trainable_sha_exact"]
        and receipt["gdn_mean_tied_all_tensors_exact"]
        and receipt["all_six_shared_per_tensor_exact"]
        and len(receipt["shared_authority_parameter_names"]) == 6
        and receipt["all_six_common_body_per_tensor_exact"]
        and len(receipt["common_body_authority_parameter_names"])
        == base.LAYERS * 8
        and receipt["gdn_no_decay_count"] == base.LAYERS * 2
        and receipt["mean_tied_no_decay_count"] == base.LAYERS * 2
        and receipt["rwkv_no_decay_count"] == 0
        and receipt["all_parameters_float32"]
    )


def _branch_parameters(module: GDN2TimeMixing) -> dict[str, list[nn.Parameter]]:
    return {
        "q": list(module.q_proj.parameters()),
        "k": list(module.k_proj.parameters()),
        "v": list(module.v_proj.parameters()),
        "f": list(module.f_proj.parameters()),
        "b": list(module.b_proj.parameters()),
        "w": list(module.w_proj.parameters()),
        "g": list(module.g_proj.parameters()),
        "o": list(module.o_norm.parameters()) + list(module.o_proj.parameters()),
        "A_log": [module.A_log],
        "dt_bias": [module.dt_bias],
    }


def _diagnostic_contract(module: GDN2TimeMixing) -> dict:
    diagnostics = module.last_diagnostics
    q_unit = diagnostics.get("q_unit")
    k_unit = diagnostics.get("k_unit")
    q_scaled = diagnostics.get("q")
    alpha = diagnostics.get("alpha")
    b = diagnostics.get("b")
    w = diagnostics.get("w")
    k = diagnostics.get("k")
    b_used = diagnostics.get("b_used")
    decayed_state = diagnostics.get("decayed_state")
    erase_read = diagnostics.get("erase_read")
    tensors = (q_unit, k_unit, q_scaled, alpha, b, w)
    if not all(isinstance(value, torch.Tensor) for value in tensors):
        return {"complete": False, "pass": False}
    assert isinstance(q_unit, torch.Tensor)
    assert isinstance(k_unit, torch.Tensor)
    assert isinstance(q_scaled, torch.Tensor)
    assert isinstance(alpha, torch.Tensor)
    assert isinstance(b, torch.Tensor)
    assert isinstance(w, torch.Tensor)
    q_norm = q_unit.norm(dim=-1)
    k_norm = k_unit.norm(dim=-1)
    q_norm_error = float(
        torch.minimum(q_norm.abs(), (q_norm - 1.0).abs()).max()
    )
    k_norm_error = float(
        torch.minimum(k_norm.abs(), (k_norm - 1.0).abs()).max()
    )
    q_scale_error = float(
        (q_scaled - q_unit * (KEY_DIM**-0.5)).abs().max()
    )
    erase_order_error = math.inf
    if all(
        isinstance(value, torch.Tensor)
        for value in (k, b_used, decayed_state, erase_read)
    ):
        assert isinstance(k, torch.Tensor)
        assert isinstance(b_used, torch.Tensor)
        assert isinstance(decayed_state, torch.Tensor)
        assert isinstance(erase_read, torch.Tensor)
        recomputed_read = torch.einsum(
            "btkv,btk->btv", decayed_state, b_used * k
        )
        erase_order_error = float((recomputed_read - erase_read).abs().max())
    finite = all(bool(torch.isfinite(value).all()) for value in tensors)
    checks = {
        "finite": finite,
        "q_l2_zero_or_unit_max_error_le_1e-5": q_norm_error <= NORM_ATOL,
        "k_l2_zero_or_unit_max_error_le_1e-5": k_norm_error <= NORM_ATOL,
        "q_only_scale_exact_le_1e-7": q_scale_error <= 1e-7,
        "alpha_open_closed_range": bool((alpha > 0).all() and (alpha <= 1).all()),
        "b_closed_unit_range": bool((b >= 0).all() and (b <= 1).all()),
        "w_closed_unit_range": bool((w >= 0).all() and (w <= 1).all()),
        "state_float32": diagnostics.get("state_dtype_float32") is True,
        "state_finite": diagnostics.get("state_finite") is True,
        "output_finite": diagnostics.get("output_finite") is True,
        "query_scaled_only": diagnostics.get("query_scaled_only") is True,
        "erase_after_decay": diagnostics.get("erase_after_decay") is True,
        "erase_read_recomputed_from_decayed_state": erase_order_error <= 1e-6,
    }
    return {
        "complete": True,
        "q_l2_zero_or_unit_max_error": q_norm_error,
        "k_l2_zero_or_unit_max_error": k_norm_error,
        "q_zero_vector_rate": float((q_norm == 0).float().mean()),
        "k_zero_vector_rate": float((k_norm == 0).float().mean()),
        "q_scale_max_error": q_scale_error,
        "erase_after_decay_read_max_error": erase_order_error,
        "alpha_min": float(alpha.min()),
        "alpha_max": float(alpha.max()),
        "b_min": float(b.min()),
        "b_max": float(b.max()),
        "w_min": float(w.min()),
        "w_max": float(w.max()),
        "checks": checks,
        "pass": all(checks.values()),
    }


def direct_activation_probe(
    model: GLIM78Model,
    train_ids: torch.Tensor,
    starts: np.ndarray,
    heldout_ids: torch.Tensor,
    device: torch.device,
) -> dict:
    model.train()
    x, y = base.make_batch(train_ids, starts.tolist(), heldout_ids, device)
    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, enabled=False):
        projected, hidden = model.hidden(x, collect_diagnostics=True)
        logits = model.head(hidden).float()
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            y.reshape(-1),
            ignore_index=-100,
        )
    loss.backward()
    layer_rows: list[dict] = []
    if isinstance(model.backbone, GDN2Backbone):
        for index, block in enumerate(model.backbone.blocks):
            layer_rows.append(
                {
                    "layer": index,
                    "branch_grad_norms": {
                        name: gradient_norm(parameters)
                        for name, parameters in _branch_parameters(block.time_mix).items()
                    },
                    "contracts": _diagnostic_contract(block.time_mix),
                }
            )
    result = {
        "loss_bpc": float(loss.detach()) / math.log(2.0),
        "activation_delta_mean_abs": float((hidden - projected).detach().abs().mean()),
        "backbone_grad_norm": gradient_norm(model.backbone.parameters()),
        "finite": bool(
            torch.isfinite(loss)
            and torch.isfinite(hidden).all()
            and torch.isfinite(logits).all()
        ),
        "input_dtype": str(x.dtype),
        "input_ndim": x.ndim,
        "input_shape": list(x.shape),
        "input_container": "list[int] -> torch.int64 tensor",
        "frame_width": int(model.projection.struct_table.shape[1]),
        "model_parameters_all_float32": all(
            parameter.dtype == torch.float32 for parameter in model.parameters()
        ),
        "autocast_enabled": False,
        "layers": layer_rows,
    }
    model.zero_grad(set_to_none=True)
    return result


def direct_activation_pass(arm_name: str, receipt: dict) -> bool:
    common = bool(
        receipt["finite"]
        and receipt["input_dtype"] == "torch.int64"
        and receipt["input_shape"] == [base.BATCH_SIZE, base.SEQ_LEN]
        and receipt["frame_width"] == 58
        and receipt["backbone_grad_norm"] > DIRECT_GRADIENT_MINIMUM
        and receipt["model_parameters_all_float32"]
        and receipt["autocast_enabled"] is False
    )
    if arm_name == "rwkv":
        return common and not receipt["layers"]
    return bool(
        common
        and len(receipt["layers"]) == base.LAYERS
        and all(layer["contracts"]["pass"] for layer in receipt["layers"])
        and all(
            value > DIRECT_GRADIENT_MINIMUM
            for layer in receipt["layers"]
            for value in layer["branch_grad_norms"].values()
        )
    )


@torch.no_grad()
def evaluate_train_gate_bpc(
    model: GLIM78Model,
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
        x, y = base.make_batch(
            train_ids, starts[offset : offset + batch_size], heldout_ids, device
        )
        with torch.autocast(device_type=device.type, enabled=False):
            logits = model(x)
            losses = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view_as(y)
        mask = y.ne(-100)
        loss_sum += float(losses[mask].sum())
        count += int(mask.sum())
        score_calls["train_gate_evaluation"] += 1
    return ((loss_sum / count) / math.log(2.0), count) if count else (math.nan, 0)


@torch.no_grad()
def evaluate_discovery_bpc(
    model: GLIM78Model,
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
    counter = "discovery_unseen" if rare_only else "discovery_regular"
    for offset in range(0, len(starts), batch_size):
        check_deadline(global_start, f"{stage}/{offset // batch_size}")
        x, y, rare_mask = base.make_eval_batch(
            discovery_ids,
            starts[offset : offset + batch_size],
            heldout_ids,
            device,
        )
        with torch.autocast(device_type=device.type, enabled=False):
            logits = model(x)
            losses = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view_as(y)
        mask = rare_mask if rare_only else y.ne(-100)
        loss_sum += float(losses[mask].sum())
        count += int(mask.sum())
        score_calls[counter] += 1
    return ((loss_sum / count) / math.log(2.0), count) if count else (math.nan, 0)


def train_arm(
    model: GLIM78Model,
    train_ids: torch.Tensor,
    train_starts: np.ndarray,
    heldout_ids: torch.Tensor,
    device: torch.device,
    steps: int,
    global_start: float,
) -> dict:
    optimizer = torch.optim.AdamW(
        optimizer_groups(model), lr=base.LEARNING_RATE
    )
    model.train()
    loss_trace: list[float] = []
    valid_characters = 0
    started = time.perf_counter()
    completion_stage = "optimizer_created"

    def receipt(status: str) -> dict:
        elapsed = time.perf_counter() - started
        return {
            "status": status,
            "registered_steps": steps,
            "steps": len(loss_trace),
            "completed_steps": len(loss_trace),
            "completion_stage": completion_stage,
            "loss_bpc_trace": list(loss_trace),
            "loss_bpc_first": loss_trace[0] if loss_trace else None,
            "loss_bpc_last": loss_trace[-1] if loss_trace else None,
            "loss_bpc_mean_last_10": float(np.mean(loss_trace[-10:]))
            if loss_trace
            else None,
            "characters": valid_characters,
            "elapsed_seconds": elapsed,
            "characters_per_second": valid_characters / max(elapsed, 1e-9),
            "gpu_peak_bytes": int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else 0,
            "autocast_enabled": False,
            "no_weight_decay_parameter_names": no_weight_decay_names(model),
        }

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        for step_index in range(steps):
            completion_stage = f"step_{step_index}_deadline"
            check_deadline(global_start, f"train/{model.arm_name}/{step_index}")
            completion_stage = f"step_{step_index}_batch"
            x, y = base.make_batch(
                train_ids, train_starts[step_index].tolist(), heldout_ids, device
            )
            completion_stage = f"step_{step_index}_zero_grad"
            optimizer.zero_grad(set_to_none=True)
            completion_stage = f"step_{step_index}_forward_loss"
            with torch.autocast(device_type=device.type, enabled=False):
                logits = model(x)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    y.reshape(-1),
                    ignore_index=-100,
                )
            completion_stage = f"step_{step_index}_finite_check"
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step_index}")
            completion_stage = f"step_{step_index}_backward"
            loss.backward()
            completion_stage = f"step_{step_index}_clip"
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            completion_stage = f"step_{step_index}_optimizer_step"
            optimizer.step()
            loss_trace.append(float(loss.detach()) / math.log(2.0))
            valid_characters += int(y.ne(-100).sum())
        completion_stage = "all_registered_steps_complete"
    except Exception as exc:
        raise TrainingInterrupted(
            f"training interrupted at {completion_stage}",
            receipt("partial"),
            exc,
        ) from exc
    return receipt("complete")


@torch.no_grad()
def trained_mean_tied_replay_probe(
    model: GLIM78Model,
    train_ids: torch.Tensor,
    starts: np.ndarray,
    heldout_ids: torch.Tensor,
    device: torch.device,
) -> dict:
    if model.arm_name != "gdn2" or not isinstance(model.backbone, GDN2Backbone):
        raise ValueError("trained replay requires a gdn2 model")
    x, _ = base.make_batch(train_ids, starts.tolist(), heldout_ids, device)
    model.eval()
    with torch.autocast(device_type=device.type, enabled=False):
        _, candidate_hidden = model.hidden(x, collect_diagnostics=True)
        candidate_logits = model.head(candidate_hidden)
        candidate_states = torch.stack(
            [
                block.time_mix.last_diagnostics["all_states"].clone()  # type: ignore[index,union-attr]
                for block in model.backbone.blocks
            ]
        )
        _, tied_hidden = model.hidden(
            x, forced_mode="mean_tied", collect_diagnostics=True
        )
        tied_logits = model.head(tied_hidden)
        tied_states = torch.stack(
            [
                block.time_mix.last_diagnostics["all_states"].clone()  # type: ignore[index,union-attr]
                for block in model.backbone.blocks
            ]
        )
    layer_state_delta = (candidate_states - tied_states).abs().amax(dim=(3, 4))
    logit_delta = (candidate_logits - tied_logits).abs().amax(dim=-1)
    layer_state_rates = (
        (layer_state_delta > REPLAY_DIFFERENCE_ATOL)
        .float()
        .mean(dim=(1, 2))
    )
    state_rate = float(layer_state_rates.min())
    logit_rate = float((logit_delta > REPLAY_DIFFERENCE_ATOL).float().mean())
    return {
        "absolute_token_threshold": REPLAY_DIFFERENCE_ATOL,
        "relative_tolerance_used": False,
        "replayed_from_zero_initial_state": True,
        "state_difference_token_rate": state_rate,
        "logit_difference_token_rate": logit_rate,
        "layer_state_difference_token_rates": [
            float(value) for value in layer_state_rates
        ],
        "state_max_abs_difference": float(layer_state_delta.max()),
        "logit_max_abs_difference": float(logit_delta.max()),
        "finite": bool(
            torch.isfinite(candidate_states).all()
            and torch.isfinite(tied_states).all()
            and torch.isfinite(candidate_logits).all()
            and torch.isfinite(tied_logits).all()
        ),
        "pass": bool(
            len(layer_state_rates) == base.LAYERS
            and bool((layer_state_rates >= 0.10).all())
            and logit_rate >= 0.10
        ),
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
    started = time.perf_counter()
    model = build_model(table, arm_name, seed).to(device)
    total_params, body_params = base.count_parameters(model)
    initial_sha = trainable_state_sha256(model)
    base_row = {
        "seed": seed,
        "shared_projection_head_seed": 61_123,
        "arm": arm_name,
        "condition": condition,
        "parameters_total": total_params,
        "parameters_backbone": body_params,
        "initial_trainable_state_sha256": initial_sha,
        "direct_activation": None,
        "direct_activation_gate_pass": False,
        "learning_gate_pass": False,
        "training": None,
        "discovery_bpc": None,
        "discovery_tokens": 0,
        "discovery_unseen_bpc": None,
        "discovery_unseen_tokens": 0,
        "output": None,
    }
    stage = "start_deadline"
    initial_bpc: float | None = None
    initial_tokens = 0
    training: dict | None = None
    final_bpc: float | None = None
    final_tokens = 0
    replay: dict | None = None
    try:
        check_deadline(global_start, f"training/{arm_name}/{condition}/start")
        stage = "direct_activation"
        direct = direct_activation_probe(
            model, train_ids, train_starts[0], heldout_ids, device
        )
        direct_pass = direct_activation_pass(arm_name, direct)
        base_row.update(
            {
                "direct_activation": direct,
                "direct_activation_gate_pass": direct_pass,
            }
        )
        if not direct_pass:
            base_row["execution_stage"] = stage
            base_row["arm_elapsed_seconds"] = time.perf_counter() - started
            raise DirectGateFailure(
                f"direct gate failed before score: {arm_name}/{condition}",
                payload=base_row,
            )
        stage = "initial_train_gate"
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
        stage = "training"
        training = train_arm(
            model,
            train_ids,
            train_starts,
            heldout_ids,
            device,
            steps,
            global_start,
        )
        stage = "final_train_gate"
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
        stage = "trained_mean_tied_replay"
        replay = (
            trained_mean_tied_replay_probe(
                model, train_ids, train_starts[0], heldout_ids, device
            )
            if arm_name == "gdn2"
            else None
        )
        learning_pass = bool(
            math.isfinite(improvement)
            and improvement >= 0.05
            and (replay is None or replay["pass"])
        )
        row = {
            **base_row,
            "execution_status": "complete",
            "execution_stage": "arm_complete",
            "initial_train_gate_bpc": initial_bpc,
            "initial_train_gate_tokens": initial_tokens,
            "final_train_gate_bpc": final_bpc,
            "final_train_gate_tokens": final_tokens,
            "train_gate_bpc_improvement": improvement,
            "trained_mean_tied_replay": replay,
            "learning_gate_pass": learning_pass,
            "training": training,
            "arm_elapsed_seconds": time.perf_counter() - started,
        }
        stage = "state_receipt"
        state = copy_state_to_cpu(model)
        check_deadline(global_start, f"training/{arm_name}/{condition}/done")
        return row, state
    except DirectGateFailure:
        raise
    except Exception as exc:
        cause = exc.cause if isinstance(exc, TrainingInterrupted) else exc
        if isinstance(exc, TrainingInterrupted):
            training = exc.payload
            stage = f"training/{training.get('completion_stage')}"
        improvement = (
            initial_bpc - final_bpc
            if initial_bpc is not None and final_bpc is not None
            else None
        )
        partial = {
            **base_row,
            "execution_status": "partial",
            "execution_stage": stage,
            "initial_train_gate_bpc": initial_bpc,
            "initial_train_gate_tokens": initial_tokens,
            "final_train_gate_bpc": final_bpc,
            "final_train_gate_tokens": final_tokens,
            "train_gate_bpc_improvement": improvement,
            "trained_mean_tied_replay": replay,
            "learning_gate_pass": False,
            "training": training,
            "arm_elapsed_seconds": time.perf_counter() - started,
            "interruption_cause_type": type(cause).__name__,
            "interruption_cause_message": str(cause),
        }
        raise ArmExecutionFailure(
            f"arm interrupted at {stage}: {type(cause).__name__}: {cause}",
            partial,
            cause,
        ) from cause
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def raw_direct_and_learning_pass(row: dict) -> bool:
    direct_ok = bool(
        row.get("direct_activation_gate_pass")
        and direct_activation_pass(row["arm"], row["direct_activation"])
    )
    improvement = row.get("train_gate_bpc_improvement")
    learning_ok = isinstance(improvement, (int, float)) and math.isfinite(
        float(improvement)
    ) and float(improvement) >= 0.05
    if row["arm"] == "gdn2":
        replay = row.get("trained_mean_tied_replay") or {}
        learning_ok = bool(
            learning_ok
            and replay.get("finite") is True
            and replay.get("absolute_token_threshold") == 1e-5
            and replay.get("relative_tolerance_used") is False
            and replay.get("state_difference_token_rate", 0.0) >= 0.10
            and len(replay.get("layer_state_difference_token_rates", []))
            == base.LAYERS
            and all(
                value >= 0.10
                for value in replay.get("layer_state_difference_token_rates", [])
            )
            and replay.get("logit_difference_token_rate", 0.0) >= 0.10
        )
    return bool(direct_ok and learning_ok and row.get("learning_gate_pass"))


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
    return int(scores.argmax())


@torch.no_grad()
def generate_one(
    model: GLIM78Model,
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
    for index in range(OUTPUT_CHARACTERS):
        check_deadline(global_start, f"generation/{prompt}/{index}")
        context = ids[-base.SEQ_LEN :]
        x = torch.tensor(context, dtype=torch.long, device=device).unsqueeze(0)
        with torch.autocast(device_type=device.type, enabled=False):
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
    model: GLIM78Model,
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
            False,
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
            True,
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
        return row.get("condition") == "shuffle"
    raw = output.get("raw_greedy", {})
    masked = output.get("reserved_row_excluded_greedy", {})
    raw_prompts = raw.get("prompts", [])
    masked_prompts = masked.get("prompts", [])
    summaries = [
        group.get(field)
        for group in (raw, masked)
        for field in (
            "mean_trigram_repetition_rate",
            "mean_pairwise_4gram_jaccard",
            "mean_unique_character_ratio",
            "mean_valid_character_ratio",
        )
    ]
    raw_recomputed = summarize_generations(raw_prompts) if len(raw_prompts) == 4 else {}
    masked_recomputed = (
        summarize_generations(masked_prompts) if len(masked_prompts) == 4 else {}
    )
    metric_names = (
        "mean_trigram_repetition_rate",
        "mean_pairwise_4gram_jaccard",
        "mean_unique_character_ratio",
        "mean_valid_character_ratio",
    )
    summaries_match_ids = all(
        abs(float(group.get(name, math.nan)) - float(recomputed.get(name, math.inf)))
        <= 1e-12
        for group, recomputed in (
            (raw, raw_recomputed),
            (masked, masked_recomputed),
        )
        for name in metric_names
    )
    return bool(
        row.get("condition") == "true"
        and output.get("prompt_count") == 4
        and output.get("characters_per_prompt") == 48
        and len(raw_prompts) == 4
        and len(masked_prompts) == 4
        and [item.get("prompt") for item in raw_prompts] == list(PROMPTS)
        and [item.get("prompt") for item in masked_prompts] == list(PROMPTS)
        and all(
            len(item.get("generated_ids", [])) == 48
            and len(item.get("generated", "")) == 48
            for item in raw_prompts + masked_prompts
        )
        and all(item.get("exclude_reserved_row") is False for item in raw_prompts)
        and all(item.get("exclude_reserved_row") is True for item in masked_prompts)
        and all(
            isinstance(value, (int, float)) and math.isfinite(float(value))
            for value in summaries
        )
        and summaries_match_ids
        and masked.get("mean_valid_character_ratio") == 1.0
        and all(
            token_id != 0
            for item in masked_prompts
            for token_id in item.get("generated_ids", [])
        )
        and output.get("primary_output_contract")
        == "candidate-free greedy next-character output; only reserved row 0 excluded"
    )


def score_integrity_contract(rows: list[dict], unseen_minimum: int) -> dict:
    tuples = [(row.get("arm"), row.get("condition")) for row in rows]
    expected = {(arm, condition) for arm in ARMS for condition in CONDITIONS}
    regular_counts = [int(row.get("discovery_tokens", 0)) for row in rows]
    unseen_counts = [int(row.get("discovery_unseen_tokens", 0)) for row in rows]
    values = [
        row.get(field)
        for row in rows
        for field in ("discovery_bpc", "discovery_unseen_bpc")
    ]
    checks = {
        "six_exact_unique_arm_condition_rows": len(tuples) == 6
        and set(tuples) == expected
        and len(set(tuples)) == 6,
        "all_discovery_bpc_values_finite": all(
            isinstance(value, (int, float)) and math.isfinite(float(value))
            for value in values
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
        raise RuntimeError(f"score integrity failed: {receipt}")
    return receipt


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
            check_deadline(global_start, f"score/{arm_name}/{condition}")
            model = build_model(tables[condition], arm_name, seed).to(device)
            model.load_state_dict(trained_states[(arm_name, condition)], strict=True)
            bpc, tokens = evaluate_discovery_bpc(
                model,
                discovery_ids,
                regular_starts,
                heldout_ids,
                device,
                False,
                global_start,
                f"regular/{arm_name}/{condition}",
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
                f"unseen/{arm_name}/{condition}",
                score_calls,
            )
            row = indexed[(arm_name, condition)]
            row.update(
                {
                    "discovery_bpc": bpc,
                    "discovery_tokens": tokens,
                    "discovery_unseen_bpc": unseen,
                    "discovery_unseen_tokens": unseen_tokens,
                    "output": evaluate_output(
                        model,
                        vocab_chars,
                        device,
                        global_start,
                        score_calls,
                    )
                    if condition == "true"
                    else None,
                }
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
            "authorize_glim79": False,
            "missing": missing,
        }
    gdn = paired["gdn2"]["true"]
    shuffled = paired["gdn2"]["shuffle"]
    tied = paired["mean_tied"]["true"]
    rwkv = paired["rwkv"]["true"]
    gdn_masked = gdn["output"]["reserved_row_excluded_greedy"]
    tied_masked = tied["output"]["reserved_row_excluded_greedy"]
    rwkv_masked = rwkv["output"]["reserved_row_excluded_greedy"]
    gdn_raw = gdn["output"]["raw_greedy"]
    tied_raw = tied["output"]["raw_greedy"]
    rwkv_raw = rwkv["output"]["raw_greedy"]
    checks = {
        "all_direct_and_learning_gates": all(
            raw_direct_and_learning_pass(row) for row in rows
        ),
        "discovery_better_than_mean_tied_by_0.02": gdn["discovery_bpc"]
        <= tied["discovery_bpc"] - 0.02,
        "discovery_better_than_rwkv_by_0.02": gdn["discovery_bpc"]
        <= rwkv["discovery_bpc"] - 0.02,
        "unseen_better_than_mean_tied_by_0.02": gdn["discovery_unseen_bpc"]
        <= tied["discovery_unseen_bpc"] - 0.02,
        "unseen_better_than_rwkv_by_0.02": gdn["discovery_unseen_bpc"]
        <= rwkv["discovery_unseen_bpc"] - 0.02,
        "gdn2_absolute_shuffle_unseen_gap_at_least_0.02": shuffled[
            "discovery_unseen_bpc"
        ]
        - gdn["discovery_unseen_bpc"]
        >= 0.02,
        "repetition_not_above_strongest_control": gdn_masked[
            "mean_trigram_repetition_rate"
        ]
        <= min(
            tied_masked["mean_trigram_repetition_rate"],
            rwkv_masked["mean_trigram_repetition_rate"],
        ),
        "prompt4gram_not_above_strongest_control": gdn_masked[
            "mean_pairwise_4gram_jaccard"
        ]
        <= min(
            tied_masked["mean_pairwise_4gram_jaccard"],
            rwkv_masked["mean_pairwise_4gram_jaccard"],
        ),
        "unique_not_below_strongest_control": gdn_masked[
            "mean_unique_character_ratio"
        ]
        >= max(
            tied_masked["mean_unique_character_ratio"],
            rwkv_masked["mean_unique_character_ratio"],
        ),
        "valid_not_below_strongest_control": gdn_raw[
            "mean_valid_character_ratio"
        ]
        >= max(
            tied_raw["mean_valid_character_ratio"],
            rwkv_raw["mean_valid_character_ratio"],
        ),
    }
    passed = all(checks.values())
    return {
        "decision": "PASS_AUTHORIZE_GLIM79_FIVE_SEEDS"
        if passed
        else "STOP_GDN2_D15_DV60_NO_CONV_FAMILY",
        "authorize_glim79": passed,
        "family_closed": not passed,
        "checks": checks,
        "raw_audit_deltas_gdn_minus_controls": {
            "discovery_vs_mean_tied": gdn["discovery_bpc"]
            - tied["discovery_bpc"],
            "discovery_vs_rwkv": gdn["discovery_bpc"] - rwkv["discovery_bpc"],
            "unseen_vs_mean_tied": gdn["discovery_unseen_bpc"]
            - tied["discovery_unseen_bpc"],
            "unseen_vs_rwkv": gdn["discovery_unseen_bpc"]
            - rwkv["discovery_unseen_bpc"],
            "absolute_shuffle_unseen_gap": shuffled["discovery_unseen_bpc"]
            - gdn["discovery_unseen_bpc"],
        },
    }


def sanitize_preflight_rows(rows: list[dict]) -> list[dict]:
    sanitized: list[dict] = []
    for row in rows:
        direct = row.get("direct_activation") or {}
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
                "direct_contract_schema_sha256": sha256_bytes(
                    json.dumps(
                        sorted(direct.keys()), separators=(",", ":")
                    ).encode()
                ),
                "one_step_training_completed": row.get("training", {}).get("steps")
                == 1
                if isinstance(row.get("training"), dict)
                else False,
                "training_elapsed_seconds": row.get("training", {}).get(
                    "elapsed_seconds"
                )
                if isinstance(row.get("training"), dict)
                else None,
                "discovery_scorer_completed": row.get("discovery_tokens", 0) > 0,
                "discovery_unseen_scorer_completed": row.get(
                    "discovery_unseen_tokens", 0
                )
                > 0,
                "discovery_bpc": "REDACTED_UNOPENED",
                "discovery_unseen_bpc": "REDACTED_UNOPENED",
                "output": "REDACTED_UNOPENED",
                "output_contract_pass": output_contract_pass(row),
                "performance_interpretation_forbidden": True,
            }
        )
    return sanitized


def sanitize_preflight_partial_row(row: dict) -> dict:
    """Keep failure provenance while redacting every performance-bearing value."""

    direct = row.get("direct_activation") or {}
    direct_safe = copy.deepcopy(direct)
    if "loss_bpc" in direct_safe:
        direct_safe["loss_bpc"] = "REDACTED_UNOPENED"
    training = row.get("training") if isinstance(row.get("training"), dict) else {}
    return {
        "seed": row.get("seed"),
        "arm": row.get("arm"),
        "condition": row.get("condition"),
        "parameters_total": row.get("parameters_total"),
        "parameters_backbone": row.get("parameters_backbone"),
        "initial_trainable_state_sha256": row.get(
            "initial_trainable_state_sha256"
        ),
        "direct_activation_gate_pass": row.get("direct_activation_gate_pass"),
        "direct_contract_schema_sha256": sha256_bytes(
            json.dumps(sorted(direct.keys()), separators=(",", ":")).encode()
        ),
        "direct_activation_values": direct_safe,
        "execution_status": row.get("execution_status", "partial"),
        "execution_stage": row.get("execution_stage"),
        "training": {
            "status": training.get("status"),
            "registered_steps": training.get("registered_steps"),
            "completed_steps": training.get("completed_steps"),
            "completion_stage": training.get("completion_stage"),
            "characters": training.get("characters", 0),
            "elapsed_seconds": training.get("elapsed_seconds"),
            "loss_bpc_trace": "REDACTED_UNOPENED",
            "loss_bpc_first": "REDACTED_UNOPENED",
            "loss_bpc_last": "REDACTED_UNOPENED",
            "loss_bpc_mean_last_10": "REDACTED_UNOPENED",
        },
        "initial_train_gate_bpc": "REDACTED_UNOPENED",
        "final_train_gate_bpc": "REDACTED_UNOPENED",
        "train_gate_bpc_improvement": "REDACTED_UNOPENED",
        "trained_mean_tied_replay": "REDACTED_UNOPENED",
        "output": "REDACTED_UNOPENED",
        "arm_elapsed_seconds": row.get("arm_elapsed_seconds"),
        "interruption_cause_type": row.get("interruption_cause_type"),
        "performance_interpretation_forbidden": True,
    }


def surrogate_judge_receipt(rows: list[dict]) -> dict:
    synthetic = _synthetic_judge_rows(pass_case=True)
    decision = judge(synthetic)
    return {
        "actual_type_judge_path_completed": set(decision["checks"])
        == REGISTERED_JUDGE_CHECKS,
        "registered_check_names": sorted(decision["checks"]),
        "performance_values_used": "synthetic_only",
        "actual_performance_values_opened": False,
    }


def _cuda_synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_complete_train_step(
    arm_name: str,
    table: torch.Tensor,
    train_ids: torch.Tensor,
    starts: np.ndarray,
    heldout_ids: torch.Tensor,
    device: torch.device,
    seed: int,
) -> dict:
    """Warm up once, then time three independent complete train steps."""

    times: list[float] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for trial in range(4):
        model = build_model(table, arm_name, seed).to(device)
        optimizer = torch.optim.AdamW(
            optimizer_groups(model), lr=base.LEARNING_RATE
        )
        _cuda_synchronize(device)
        started = time.perf_counter()
        x, y = base.make_batch(train_ids, starts.tolist(), heldout_ids, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=False):
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                ignore_index=-100,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        _cuda_synchronize(device)
        elapsed = time.perf_counter() - started
        if trial:
            times.append(elapsed)
        del optimizer, model, x, y, logits, loss
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {
        "warmup_steps": 1,
        "measured_independent_steps": 3,
        "seconds": times,
        "median_seconds": float(statistics.median(times)),
        "complete_path": (
            "batch+zero_grad+forward+ce+backward+clip_grad_norm+AdamW_step"
        ),
        "autocast_enabled": False,
        "gpu_peak_bytes": int(torch.cuda.max_memory_allocated(device))
        if device.type == "cuda"
        else 0,
    }


def manual_gdn2_reference(
    module: GDN2TimeMixing,
    x: torch.Tensor,
    mode: str,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent literal implementation of the registered recurrent formula."""

    dtype = x.dtype
    state = (
        torch.zeros(x.shape[0], KEY_DIM, VALUE_DIM, dtype=dtype, device=x.device)
        if initial_state is None
        else initial_state
    )
    outputs: list[torch.Tensor] = []
    states: list[torch.Tensor] = []
    for index in range(x.shape[1]):
        item = x[:, index]
        q_raw = F.silu(F.linear(item, module.q_proj.weight))
        k_raw = F.silu(F.linear(item, module.k_proj.weight))
        q = F.normalize(q_raw, p=2.0, dim=-1, eps=1e-12) * (KEY_DIM**-0.5)
        k = F.normalize(k_raw, p=2.0, dim=-1, eps=1e-12)
        v = F.silu(F.linear(item, module.v_proj.weight))
        f_hidden = F.linear(item, module.f_proj[0].weight)
        f = F.linear(f_hidden, module.f_proj[1].weight)
        alpha = torch.exp(
            -torch.exp(module.A_log).view(1, 1)
            * F.softplus(f + module.dt_bias.view(1, KEY_DIM))
        )
        b = torch.sigmoid(F.linear(item, module.b_proj.weight))
        w = torch.sigmoid(F.linear(item, module.w_proj.weight))
        if mode == "mean_tied":
            beta = 0.5 * (b.mean(dim=-1, keepdim=True) + w.mean(dim=-1, keepdim=True))
            b_used = beta.expand_as(b)
            w_used = beta.expand_as(w)
        elif mode == "gdn2":
            b_used, w_used = b, w
        else:
            raise ValueError(mode)
        decayed = alpha.unsqueeze(-1) * state
        read = torch.einsum("bkv,bk->bv", decayed, b_used * k)
        state = decayed + k.unsqueeze(-1) * (w_used * v - read).unsqueeze(-2)
        state_read = torch.einsum("bkv,bk->bv", state, q)
        normalized = state_read * torch.rsqrt(
            state_read.square().mean(dim=-1, keepdim=True) + module.o_norm.eps
        )
        normalized = normalized * module.o_norm.weight
        g_hidden = F.linear(item, module.g_proj[0].weight)
        g = F.linear(
            g_hidden, module.g_proj[1].weight, module.g_proj[1].bias
        )
        output = F.linear(
            normalized * F.silu(g), module.o_proj.weight
        )
        outputs.append(output)
        states.append(state)
    return torch.stack(outputs, dim=1), state, torch.stack(states, dim=1)


def explicit_step_path(
    module: GDN2TimeMixing, x: torch.Tensor, mode: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    state = torch.zeros(
        x.shape[0], KEY_DIM, VALUE_DIM, dtype=x.dtype, device=x.device
    )
    outputs: list[torch.Tensor] = []
    states: list[torch.Tensor] = []
    for index in range(x.shape[1]):
        output, state, _ = module.step(x[:, index], state, forced_mode=mode)
        outputs.append(output)
        states.append(state)
    return torch.stack(outputs, dim=1), state, torch.stack(states, dim=1)


def _max_abs(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left.detach() - right.detach()).abs().max())


def _max_parameter_difference(left: nn.Module, right: nn.Module) -> float:
    right_params = dict(right.named_parameters())
    return max(
        _max_abs(parameter, right_params[name])
        for name, parameter in left.named_parameters()
    )


def _max_gradient_difference(left: nn.Module, right: nn.Module) -> float:
    right_params = dict(right.named_parameters())
    differences = []
    for name, parameter in left.named_parameters():
        other = right_params[name]
        if parameter.grad is None or other.grad is None:
            differences.append(math.inf)
        else:
            differences.append(_max_abs(parameter.grad, other.grad))
    return max(differences)


def _long_float32_equivalence() -> dict:
    base.seed_everything(780_201)
    module = GDN2TimeMixing("gdn2").float()
    x = torch.randn(base.BATCH_SIZE, base.SEQ_LEN, base.HIDDEN, dtype=torch.float32)
    modes: dict[str, dict] = {}
    for mode in ("gdn2", "mean_tied"):
        full = module.forward_with_state(x, forced_mode=mode)
        step = explicit_step_path(module, x, mode)
        manual = manual_gdn2_reference(module, x, mode)
        values = {
            "full_vs_step_output": _max_abs(full[0], step[0]),
            "full_vs_step_all_states": _max_abs(full[2], step[2]),
            "full_vs_step_final_state": _max_abs(full[1], step[1]),
            "full_vs_manual_output": _max_abs(full[0], manual[0]),
            "full_vs_manual_all_states": _max_abs(full[2], manual[2]),
            "full_vs_manual_final_state": _max_abs(full[1], manual[1]),
        }
        modes[mode] = {
            "max_abs": values,
            "pass": max(values.values()) <= LONG_FORWARD_ATOL,
        }
    return {
        "fixture": {
            "batch": base.BATCH_SIZE,
            "length": base.SEQ_LEN,
            "hidden": base.HIDDEN,
            "key_dim": KEY_DIM,
            "value_dim": VALUE_DIM,
            "dtype": "torch.float32",
        },
        "atol": LONG_FORWARD_ATOL,
        "rtol_used": False,
        "modes": modes,
        "pass": all(row["pass"] for row in modes.values()),
    }


def _optimizer_for_core(module: nn.Module) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        optimizer_groups(module), lr=base.LEARNING_RATE
    )


def _small_float64_optimizer_equivalence() -> dict:
    base.seed_everything(780_202)
    authority = GDN2TimeMixing("gdn2").double()
    modules = {
        "full": copy.deepcopy(authority),
        "step": copy.deepcopy(authority),
        "manual": copy.deepcopy(authority),
    }
    x = torch.randn(2, 5, base.HIDDEN, dtype=torch.float64)
    targets = torch.randn(2, 5, base.HIDDEN, dtype=torch.float64)
    outputs: dict[str, torch.Tensor] = {}
    finals: dict[str, torch.Tensor] = {}
    losses: dict[str, torch.Tensor] = {}
    for name, module in modules.items():
        if name == "full":
            output, final, _ = module.forward_with_state(x, forced_mode="gdn2")
        elif name == "step":
            output, final, _ = explicit_step_path(module, x, "gdn2")
        else:
            output, final, _ = manual_gdn2_reference(module, x, "gdn2")
        outputs[name] = output
        finals[name] = final
        losses[name] = (output - targets).square().mean() + 0.01 * final.square().mean()
        losses[name].backward()
    forward_diff = max(
        _max_abs(outputs["full"], outputs[name])
        for name in ("step", "manual")
    )
    final_diff = max(
        _max_abs(finals["full"], finals[name])
        for name in ("step", "manual")
    )
    loss_diff = max(
        abs(float(losses["full"].detach() - losses[name].detach()))
        for name in ("step", "manual")
    )
    gradient_diff = max(
        _max_gradient_difference(modules["full"], modules[name])
        for name in ("step", "manual")
    )
    optimizers = {name: _optimizer_for_core(module) for name, module in modules.items()}
    for optimizer in optimizers.values():
        optimizer.step()
    step_diff = max(
        _max_parameter_difference(modules["full"], modules[name])
        for name in ("step", "manual")
    )
    checks = {
        "forward": max(forward_diff, final_diff) <= SHORT_FORWARD_ATOL,
        "loss": loss_diff <= SHORT_LOSS_ATOL,
        "all_gradients": gradient_diff <= SHORT_GRAD_ATOL,
        "adamw_poststep": step_diff <= SHORT_STEP_ATOL,
    }
    return {
        "fixture": "B2_T5_D96_float64_output_plus_final_state_loss",
        "forward_max_abs": forward_diff,
        "final_state_max_abs": final_diff,
        "loss_max_abs": loss_diff,
        "all_gradient_max_abs": gradient_diff,
        "adamw_poststep_max_abs": step_diff,
        "tolerances": {
            "forward": SHORT_FORWARD_ATOL,
            "loss": SHORT_LOSS_ATOL,
            "gradient": SHORT_GRAD_ATOL,
            "adamw": SHORT_STEP_ATOL,
            "rtol_used": False,
        },
        "checks": checks,
        "pass": all(checks.values()),
    }


def _mean_tied_and_formula_fixture() -> dict:
    base.seed_everything(780_203)
    module = GDN2TimeMixing("gdn2").double()
    x = torch.randn(3, base.HIDDEN, dtype=torch.float64, requires_grad=True)
    state = torch.randn(3, KEY_DIM, VALUE_DIM, dtype=torch.float64)
    projected = module._project(x, forced_mode="mean_tied")
    expected_beta = 0.5 * (
        projected["b"].mean(dim=-1, keepdim=True)
        + projected["w"].mean(dim=-1, keepdim=True)
    )
    beta_diff = _max_abs(projected["beta"], expected_beta)
    b_broadcast_diff = _max_abs(
        projected["b_used"], expected_beta.expand_as(projected["b"])
    )
    w_broadcast_diff = _max_abs(
        projected["w_used"], expected_beta.expand_as(projected["w"])
    )
    output, next_state, values = module.step(x, state, forced_mode="mean_tied")
    expected_decayed = values["alpha"].unsqueeze(-1) * state
    expected_read = torch.einsum(
        "bkv,bk->bv", expected_decayed, values["b_used"] * values["k"]
    )
    expected_state = expected_decayed + values["k"].unsqueeze(-1) * (
        values["w_used"] * values["v"] - expected_read
    ).unsqueeze(-2)
    decay_diff = _max_abs(values["decayed_state"], expected_decayed)
    erase_diff = _max_abs(values["erase_read"], expected_read)
    state_diff = _max_abs(next_state, expected_state)
    q_scale_diff = _max_abs(
        values["q"], values["q_unit"] * (KEY_DIM**-0.5)
    )
    loss = output.square().mean() + next_state.square().mean()
    loss.backward()
    b_grad = gradient_norm(module.b_proj.parameters())
    w_grad = gradient_norm(module.w_proj.parameters())
    checks = {
        "beta_after_sigmoid_mean_exact": beta_diff == 0.0,
        "beta_key_broadcast_exact": b_broadcast_diff == 0.0,
        "beta_value_broadcast_exact": w_broadcast_diff == 0.0,
        "decay_before_erase_exact": max(decay_diff, erase_diff, state_diff) <= 1e-12,
        "query_only_scale_exact": q_scale_diff <= 1e-12,
        "b_gradient_alive": b_grad > DIRECT_GRADIENT_MINIMUM,
        "w_gradient_alive": w_grad > DIRECT_GRADIENT_MINIMUM,
    }
    return {
        "beta_max_abs": beta_diff,
        "b_broadcast_max_abs": b_broadcast_diff,
        "w_broadcast_max_abs": w_broadcast_diff,
        "decayed_state_max_abs": decay_diff,
        "erase_read_max_abs": erase_diff,
        "next_state_max_abs": state_diff,
        "q_only_scale_max_abs": q_scale_diff,
        "b_projection_grad_norm": b_grad,
        "w_projection_grad_norm": w_grad,
        "checks": checks,
        "pass": all(checks.values()),
    }


def _zero_vector_normalization_fixture() -> dict:
    base.seed_everything(780_206)
    module = GDN2TimeMixing("gdn2").float()
    x = torch.randn(2, 3, base.HIDDEN)
    x[0, 0].zero_()
    module.forward_with_state(x, collect_diagnostics=True)
    contract = _diagnostic_contract(module)
    q_unit = module.last_diagnostics["q_unit"]
    k_unit = module.last_diagnostics["k_unit"]
    assert isinstance(q_unit, torch.Tensor)
    assert isinstance(k_unit, torch.Tensor)
    q_norm = q_unit.norm(dim=-1)
    k_norm = k_unit.norm(dim=-1)
    nonzero_positions = torch.ones_like(q_norm, dtype=torch.bool)
    nonzero_positions[0, 0] = False
    checks = {
        "explicit_zero_q_stays_zero": float(q_norm[0, 0]) == 0.0,
        "explicit_zero_k_stays_zero": float(k_norm[0, 0]) == 0.0,
        "nonzero_q_is_unit": bool(
            ((q_norm[nonzero_positions] - 1.0).abs() <= NORM_ATOL).all()
        ),
        "nonzero_k_is_unit": bool(
            ((k_norm[nonzero_positions] - 1.0).abs() <= NORM_ATOL).all()
        ),
        "zero_or_unit_contract_passes": contract["pass"],
    }
    return {"contract": contract, "checks": checks, "pass": all(checks.values())}


def _float32_under_outer_autocast_fixture() -> dict:
    base.seed_everything(780_204)
    table = torch.randn(64, 58)
    ids = torch.randint(0, 64, (2, 12), dtype=torch.long)
    outputs: dict[str, str] = {}
    parameter_dtypes: dict[str, bool] = {}
    for arm in ARMS:
        model = build_model(table, arm, 780_204)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            output = model(ids)
        outputs[arm] = str(output.dtype)
        parameter_dtypes[arm] = all(
            parameter.dtype == torch.float32 for parameter in model.parameters()
        )
    module = GDN2TimeMixing("gdn2").float()
    x = torch.randn(2, 12, base.HIDDEN)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        core_output, final_state, all_states = module.forward_with_state(x)
    checks = {
        "all_three_body_outputs_float32": all(
            value == "torch.float32" for value in outputs.values()
        ),
        "all_three_parameter_sets_float32": all(parameter_dtypes.values()),
        "gdn_output_float32": core_output.dtype == torch.float32,
        "gdn_final_state_float32": final_state.dtype == torch.float32,
        "gdn_all_states_float32": all_states.dtype == torch.float32,
    }
    return {
        "outer_autocast_dtype": "torch.bfloat16",
        "model_output_dtypes": outputs,
        "model_parameters_float32": parameter_dtypes,
        "gdn_output_dtype": str(core_output.dtype),
        "gdn_final_state_dtype": str(final_state.dtype),
        "gdn_all_states_dtype": str(all_states.dtype),
        "checks": checks,
        "pass": all(checks.values()),
    }


def _synthetic_prompt_rows(valid_ratio: float = 1.0) -> list[dict]:
    rows = []
    for prompt_index, prompt in enumerate(PROMPTS):
        ids = [1 + ((prompt_index * 13 + index) % 47) for index in range(48)]
        zero_count = int(round((1.0 - valid_ratio) * 48))
        for index in range(zero_count):
            ids[index] = 0
        rows.append(
            {
                "prompt": prompt,
                "exclude_reserved_row": False,
                "generated": "가" * 48,
                "generated_ids": ids,
                **sequence_metrics(ids),
            }
        )
    return rows


def _synthetic_output(raw_valid: float = 1.0) -> dict:
    raw = _synthetic_prompt_rows(raw_valid)
    masked = copy.deepcopy(_synthetic_prompt_rows(1.0))
    for item in masked:
        item["exclude_reserved_row"] = True
    return {
        "raw_greedy": summarize_generations(raw),
        "reserved_row_excluded_greedy": summarize_generations(masked),
        "primary_output_contract": (
            "candidate-free greedy next-character output; only reserved row 0 excluded"
        ),
        "prompt_count": 4,
        "characters_per_prompt": 48,
    }


def _synthetic_direct(arm: str) -> dict:
    layers = []
    if arm != "rwkv":
        layers = [
            {
                "layer": index,
                "branch_grad_norms": {
                    name: 0.1
                    for name in (
                        "q",
                        "k",
                        "v",
                        "f",
                        "b",
                        "w",
                        "g",
                        "o",
                        "A_log",
                        "dt_bias",
                    )
                },
                "contracts": {"pass": True},
            }
            for index in range(base.LAYERS)
        ]
    return {
        "finite": True,
        "input_dtype": "torch.int64",
        "input_shape": [8, 128],
        "frame_width": 58,
        "backbone_grad_norm": 0.1,
        "model_parameters_all_float32": True,
        "autocast_enabled": False,
        "layers": layers,
    }


def _synthetic_judge_rows(pass_case: bool = True) -> list[dict]:
    rows = []
    for arm in ARMS:
        for condition in CONDITIONS:
            candidate = arm == "gdn2"
            regular = 1.00 if candidate else 1.10
            unseen = 1.00 if candidate and condition == "true" else 1.10
            row = {
                "arm": arm,
                "condition": condition,
                "direct_activation": _synthetic_direct(arm),
                "direct_activation_gate_pass": True,
                "train_gate_bpc_improvement": 0.10,
                "trained_mean_tied_replay": {
                    "finite": True,
                    "absolute_token_threshold": 1e-5,
                    "relative_tolerance_used": False,
                    "state_difference_token_rate": 0.5,
                    "layer_state_difference_token_rates": [0.5, 0.5],
                    "logit_difference_token_rate": 0.5,
                }
                if arm == "gdn2"
                else None,
                "learning_gate_pass": True,
                "discovery_bpc": regular,
                "discovery_tokens": 100,
                "discovery_unseen_bpc": unseen,
                "discovery_unseen_tokens": 40,
                "output": _synthetic_output(1.0) if condition == "true" else None,
            }
            rows.append(row)
    if not pass_case:
        next(
            row
            for row in rows
            if row["arm"] == "gdn2" and row["condition"] == "true"
        )["discovery_bpc"] = 1.20
    return rows


def _judge_fixture() -> dict:
    passing = judge(_synthetic_judge_rows(True))
    failing = judge(_synthetic_judge_rows(False))
    checks = {
        "pass_case_authorizes_glim79": passing["decision"]
        == "PASS_AUTHORIZE_GLIM79_FIVE_SEEDS",
        "fail_case_closes_exact_family": failing["decision"]
        == "STOP_GDN2_D15_DV60_NO_CONV_FAMILY",
        "judge_check_names_exact": set(passing["checks"])
        == REGISTERED_JUDGE_CHECKS,
    }
    return {
        "pass_decision": passing["decision"],
        "fail_decision": failing["decision"],
        "check_names": sorted(passing["checks"]),
        "checks": checks,
        "pass": all(checks.values()),
    }


def _score_integrity_invalid_fixtures() -> dict:
    valid = _synthetic_judge_rows(True)
    cases: dict[str, list[dict]] = {}
    nan_case = copy.deepcopy(valid)
    nan_case[0]["discovery_bpc"] = math.nan
    cases["nan_bpc"] = nan_case
    zero_case = copy.deepcopy(valid)
    for row in zero_case:
        row["discovery_tokens"] = 0
    cases["zero_regular_tokens"] = zero_case
    mismatch = copy.deepcopy(valid)
    mismatch[0]["discovery_unseen_tokens"] = 41
    cases["count_mismatch"] = mismatch
    output_nan = copy.deepcopy(valid)
    true_row = next(row for row in output_nan if row["condition"] == "true")
    true_row["output"]["raw_greedy"]["mean_valid_character_ratio"] = math.nan
    cases["output_nan"] = output_nan
    results = {}
    for name, rows in cases.items():
        try:
            require_score_integrity(rows, 32)
        except RuntimeError:
            results[name] = True
        else:
            results[name] = False
    results["valid_fixture_passes"] = score_integrity_contract(valid, 32)["pass"]
    return results


def classify_failure(
    mode: str,
    exc: Exception,
    arm: str | None,
    condition: str | None,
) -> str:
    if mode == "preflight":
        return "PREFLIGHT_BLOCKED_NO_VERDICT"
    cause = exc.cause if isinstance(exc, ArmExecutionFailure) else exc
    if isinstance(cause, TimeoutError):
        return "BUDGET_LIMITED_NO_VERDICT"
    if isinstance(cause, (DirectGateFailure, LearningGateFailure)):
        if arm == "gdn2" and condition == "true":
            return "VALID_CANDIDATE_GATE_FAIL_CLOSE_FAMILY"
        return "INVALID_CONTROL_FAILURE_NO_VERDICT"
    return "INVALID_NO_VERDICT"


def _error_taxonomy_fixture() -> dict:
    return {
        "candidate_direct_is_valid_close": classify_failure(
            "run", DirectGateFailure("x"), "gdn2", "true"
        )
        == "VALID_CANDIDATE_GATE_FAIL_CLOSE_FAMILY",
        "candidate_learning_is_valid_close": classify_failure(
            "run", LearningGateFailure("x"), "gdn2", "true"
        )
        == "VALID_CANDIDATE_GATE_FAIL_CLOSE_FAMILY",
        "tied_failure_is_invalid_control": classify_failure(
            "run", DirectGateFailure("x"), "mean_tied", "true"
        )
        == "INVALID_CONTROL_FAILURE_NO_VERDICT",
        "rwkv_failure_is_invalid_control": classify_failure(
            "run", LearningGateFailure("x"), "rwkv", "true"
        )
        == "INVALID_CONTROL_FAILURE_NO_VERDICT",
        "shuffle_failure_is_invalid_control": classify_failure(
            "run", DirectGateFailure("x"), "gdn2", "shuffle"
        )
        == "INVALID_CONTROL_FAILURE_NO_VERDICT",
        "run_timeout_is_budget_limited": classify_failure(
            "run", TimeoutError("x"), "gdn2", "true"
        )
        == "BUDGET_LIMITED_NO_VERDICT",
        "preflight_timeout_is_preflight_blocked": classify_failure(
            "preflight", TimeoutError("x"), "gdn2", "true"
        )
        == "PREFLIGHT_BLOCKED_NO_VERDICT",
        "implementation_is_invalid": classify_failure(
            "run", RuntimeError("x"), "gdn2", "true"
        )
        == "INVALID_NO_VERDICT",
    }


def _partial_arm_receipt_fixture() -> dict:
    payload = {
        "arm": "gdn2",
        "condition": "true",
        "direct_activation": {"finite": True},
        "direct_activation_gate_pass": True,
        "execution_status": "partial",
        "execution_stage": "training/step_3_backward",
        "training": {
            "status": "partial",
            "registered_steps": 60,
            "completed_steps": 3,
            "completion_stage": "step_3_backward",
            "loss_bpc_trace": [9.0, 8.5, 8.0],
            "characters": 3000,
            "elapsed_seconds": 1.25,
        },
        "arm_elapsed_seconds": 1.5,
    }
    timeout = ArmExecutionFailure("timeout", copy.deepcopy(payload), TimeoutError("x"))
    nonfinite = ArmExecutionFailure(
        "nonfinite", copy.deepcopy(payload), FloatingPointError("x")
    )
    preserved = timeout.payload
    return {
        "base_direct_row_preserved": preserved["direct_activation_gate_pass"] is True,
        "completed_stage_preserved": preserved["execution_stage"]
        == "training/step_3_backward",
        "loss_trace_preserved": preserved["training"]["loss_bpc_trace"]
        == [9.0, 8.5, 8.0],
        "characters_preserved": preserved["training"]["characters"] == 3000,
        "elapsed_preserved": preserved["training"]["elapsed_seconds"] == 1.25,
        "run_timeout_classification_preserved": classify_failure(
            "run", timeout, "gdn2", "true"
        )
        == "BUDGET_LIMITED_NO_VERDICT",
        "run_nonfinite_classification_preserved": classify_failure(
            "run", nonfinite, "gdn2", "true"
        )
        == "INVALID_NO_VERDICT",
        "preflight_timeout_classification_preserved": classify_failure(
            "preflight", timeout, "gdn2", "true"
        )
        == "PREFLIGHT_BLOCKED_NO_VERDICT",
    }


def _runtime_environment_fixture() -> dict:
    current = {
        "python": "3.12.0",
        "torch": "2.9.0+cu128",
        "cuda": "12.8",
        "device": "NVIDIA GeForce RTX 3060 Ti",
    }
    same = copy.deepcopy(current)
    other_gpu = {**current, "device": "NVIDIA H100 PCIe"}
    other_torch = {**current, "torch": "2.9.1+cu128"}
    other_cuda = {**current, "cuda": "12.9"}
    return {
        "same_environment_accepted": _runtime_environment_exact(same, current),
        "different_gpu_receipt_rejected": not _runtime_environment_exact(
            other_gpu, current
        ),
        "different_torch_receipt_rejected": not _runtime_environment_exact(
            other_torch, current
        ),
        "different_cuda_receipt_rejected": not _runtime_environment_exact(
            other_cuda, current
        ),
    }


def _preflight_receipt_contract_fixture() -> dict:
    rows = []
    for arm in ARMS:
        for condition in CONDITIONS:
            total, body = (
                (EXPECTED_GDN_TOTAL, EXPECTED_GDN_BODY)
                if arm in {"gdn2", "mean_tied"}
                else (EXPECTED_RWKV_TOTAL, EXPECTED_RWKV_BODY)
            )
            rows.append(
                {
                    "seed": PREFLIGHT_SEED,
                    "arm": arm,
                    "condition": condition,
                    "parameters_total": total,
                    "parameters_backbone": body,
                    "initial_trainable_state_sha256": hashlib.sha256(
                        arm.encode()
                    ).hexdigest(),
                    "direct_activation_gate_pass": True,
                    "direct_contract_schema_sha256": "a" * 64,
                    "one_step_training_completed": True,
                    "training_elapsed_seconds": 1.0,
                    "discovery_scorer_completed": True,
                    "discovery_unseen_scorer_completed": True,
                    "discovery_bpc": "REDACTED_UNOPENED",
                    "discovery_unseen_bpc": "REDACTED_UNOPENED",
                    "output": "REDACTED_UNOPENED",
                    "output_contract_pass": True,
                    "performance_interpretation_forbidden": True,
                }
            )
    receipt = {
        "arms": rows,
        "preflight_checks": {
            key: True for key in REGISTERED_PREFLIGHT_CHECKS
        },
        "preflight_dry_judge_receipt": {
            "actual_type_judge_path_completed": True,
            "registered_check_names": sorted(REGISTERED_JUDGE_CHECKS),
            "performance_values_used": "synthetic_only",
            "actual_performance_values_opened": False,
        },
        "score_integrity_receipt_redacted": {
            "pass": True,
            "checks": {
                key: True for key in REGISTERED_SCORE_INTEGRITY_CHECKS
            },
            "token_counts": "REDACTED_UNOPENED",
        },
        "preflight_run_score_open_recheck_receipt": {
            "parameter_contract_rechecked": True,
            "initialization_contract_rechecked": True,
        },
        "runtime_prediction": {
            "pass": True,
            "predicted_full_run_seconds": 400.0,
            "preflight_elapsed_seconds_final": 120.0,
        },
        "elapsed_seconds": 120.0,
        "performance_score_opened": False,
        "performance_score_first_open_unix": None,
        "errors": [],
        "partial_arm_receipts": [],
        "gap_model_calls": 0,
        "confirmation_model_calls": 0,
        "model_score_calls": {"gap": 0, "confirmation": 0},
    }
    missing_key = copy.deepcopy(receipt)
    missing_key["preflight_checks"].pop(next(iter(REGISTERED_PREFLIGHT_CHECKS)))
    extra_key = copy.deepcopy(receipt)
    extra_key["preflight_checks"]["foo"] = True
    raw_score = copy.deepcopy(receipt)
    raw_score["arms"][0]["discovery_bpc"] = 4.0
    missing_dry = copy.deepcopy(receipt)
    missing_dry.pop("preflight_dry_judge_receipt")
    too_slow = copy.deepcopy(receipt)
    too_slow["elapsed_seconds"] = 180.0001
    too_slow["runtime_prediction"]["preflight_elapsed_seconds_final"] = 180.0001
    return {
        "valid_receipt_passes": _preflight_receipt_core_contract(receipt)["pass"],
        "missing_registered_check_rejected": not _preflight_receipt_core_contract(
            missing_key
        )["pass"],
        "extra_registered_check_rejected": not _preflight_receipt_core_contract(
            extra_key
        )["pass"],
        "unredacted_score_rejected": not _preflight_receipt_core_contract(
            raw_score
        )["pass"],
        "missing_dry_judge_rejected": not _preflight_receipt_core_contract(
            missing_dry
        )["pass"],
        "final_elapsed_over_limit_rejected": not _preflight_receipt_core_contract(
            too_slow
        )["pass"],
    }


def _preflight_partial_redaction_fixture() -> dict:
    raw = {
        "seed": PREFLIGHT_SEED,
        "arm": "gdn2",
        "condition": "true",
        "parameters_total": EXPECTED_GDN_TOTAL,
        "parameters_backbone": EXPECTED_GDN_BODY,
        "initial_trainable_state_sha256": "b" * 64,
        "direct_activation_gate_pass": True,
        "direct_activation": {
            "loss_bpc": 9.2,
            "finite": True,
            "backbone_grad_norm": 0.5,
            "layers": [
                {
                    "branch_grad_norms": {"q": 0.01},
                    "contracts": {
                        "q_l2_zero_or_unit_max_error": 0.0,
                        "pass": True,
                    },
                }
            ],
        },
        "execution_status": "partial",
        "execution_stage": "training/step_3_backward",
        "initial_train_gate_bpc": 8.1,
        "final_train_gate_bpc": 7.8,
        "train_gate_bpc_improvement": 0.3,
        "trained_mean_tied_replay": {"state_max_abs_difference": 0.2},
        "training": {
            "status": "partial",
            "registered_steps": 60,
            "completed_steps": 3,
            "completion_stage": "step_3_backward",
            "loss_bpc_trace": [9.0, 8.5, 8.0],
            "loss_bpc_first": 9.0,
            "loss_bpc_last": 8.0,
            "loss_bpc_mean_last_10": 8.5,
            "characters": 3000,
            "elapsed_seconds": 1.25,
        },
        "output": {"generated": "leak"},
        "arm_elapsed_seconds": 1.5,
        "interruption_cause_type": "TimeoutError",
    }
    redacted = sanitize_preflight_partial_row(raw)
    serialized = json.dumps(redacted, ensure_ascii=False)
    return {
        "all_bpc_fields_redacted": all(
            value == "REDACTED_UNOPENED"
            for key, value in {
                "initial_train_gate_bpc": redacted["initial_train_gate_bpc"],
                "final_train_gate_bpc": redacted["final_train_gate_bpc"],
                "train_gate_bpc_improvement": redacted[
                    "train_gate_bpc_improvement"
                ],
                **{
                    key: redacted["training"][key]
                    for key in (
                        "loss_bpc_trace",
                        "loss_bpc_first",
                        "loss_bpc_last",
                        "loss_bpc_mean_last_10",
                    )
                },
            }.items()
        ),
        "direct_loss_redacted": redacted["direct_activation_values"]["loss_bpc"]
        == "REDACTED_UNOPENED",
        "direct_structural_values_preserved": redacted[
            "direct_activation_values"
        ]["finite"]
        is True
        and redacted["direct_activation_values"]["backbone_grad_norm"] == 0.5
        and redacted["direct_activation_values"]["layers"][0][
            "branch_grad_norms"
        ]["q"]
        == 0.01
        and redacted["direct_activation_values"]["layers"][0]["contracts"][
            "q_l2_zero_or_unit_max_error"
        ]
        == 0.0,
        "replay_and_output_redacted": redacted["trained_mean_tied_replay"]
        == "REDACTED_UNOPENED"
        and redacted["output"] == "REDACTED_UNOPENED",
        "raw_numeric_scores_absent": "9.2" not in serialized
        and "8.1" not in serialized
        and "7.8" not in serialized,
        "stage_count_time_preserved": redacted["execution_stage"]
        == "training/step_3_backward"
        and redacted["training"]["completed_steps"] == 3
        and redacted["training"]["characters"] == 3000
        and redacted["training"]["elapsed_seconds"] == 1.25,
    }


def _output_and_prompt_fixture() -> dict:
    true_row = {"condition": "true", "output": _synthetic_output(0.75)}
    bad = copy.deepcopy(true_row)
    bad["output"]["reserved_row_excluded_greedy"]["prompts"][0][
        "generated_ids"
    ][0] = 0
    prompt_sha = sha256_bytes(
        json.dumps(
            list(PROMPTS), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    )
    checks = {
        "prompt_sha_exact": prompt_sha == PROMPTS_SHA256,
        "prompt_tuple_exactly_matches_glim77": tuple(PROMPTS)
        == tuple(harness77.PROMPTS),
        "valid_raw_masked_contract": output_contract_pass(true_row),
        "masked_reserved_row_violation_rejected": not output_contract_pass(bad),
        "raw_valid_is_id_nonzero": true_row["output"]["raw_greedy"][
            "mean_valid_character_ratio"
        ]
        == float(
            np.mean(
                [
                    sum(token_id != 0 for token_id in item["generated_ids"]) / 48
                    for item in true_row["output"]["raw_greedy"]["prompts"]
                ]
            )
        ),
    }
    return {
        "prompt_sha256": prompt_sha,
        "checks": checks,
        "pass": all(checks.values()),
    }


def self_test() -> dict:
    started = time.perf_counter()
    table = torch.randn(2561, 58)
    shuffled = table[torch.arange(table.shape[0] - 1, -1, -1)].contiguous()
    parameters = parameter_contract(table, seed=780_205)
    initialization = initialization_contract(table, shuffled, seed=780_205)
    long_equivalence = _long_float32_equivalence()
    short_equivalence = _small_float64_optimizer_equivalence()
    tied_formula = _mean_tied_and_formula_fixture()
    zero_normalization = _zero_vector_normalization_fixture()
    autocast = _float32_under_outer_autocast_fixture()
    output_prompt = _output_and_prompt_fixture()
    judge_fixture = _judge_fixture()
    integrity = _score_integrity_invalid_fixtures()
    error_taxonomy = _error_taxonomy_fixture()
    partial_arm = _partial_arm_receipt_fixture()
    runtime_environment = _runtime_environment_fixture()
    preflight_receipt = _preflight_receipt_contract_fixture()
    preflight_partial = _preflight_partial_redaction_fixture()
    checks = {
        "card_sha_frozen": sha256_file(CARD_PATH) == EXPECTED_CARD_SHA256,
        "parameter_contract": parameter_contract_pass(parameters),
        "initialization_contract": initialization_contract_pass(initialization),
        "long_float32_full_step_manual": long_equivalence["pass"],
        "small_float64_loss_grad_adamw": short_equivalence["pass"],
        "mean_tied_and_formula": tied_formula["pass"],
        "zero_or_unit_normalization": zero_normalization["pass"],
        "float32_under_outer_autocast": autocast["pass"],
        "output_and_prompt": output_prompt["pass"],
        "judge_fixture": judge_fixture["pass"],
        "score_integrity_invalid_fixtures": all(integrity.values()),
        "error_taxonomy": all(error_taxonomy.values()),
        "partial_arm_receipt": all(partial_arm.values()),
        "runtime_environment_receipt": all(runtime_environment.values()),
        "preflight_receipt_exact_schema": all(preflight_receipt.values()),
        "preflight_partial_redaction": all(preflight_partial.values()),
    }
    return {
        "experiment": EXPERIMENT,
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "parameter_contract": parameters,
        "initialization_contract": initialization,
        "long_float32_equivalence": long_equivalence,
        "small_float64_equivalence": short_equivalence,
        "mean_tied_and_formula_fixture": tied_formula,
        "zero_vector_normalization_fixture": zero_normalization,
        "autocast_fixture": autocast,
        "output_and_prompt_fixture": output_prompt,
        "judge_fixture": judge_fixture,
        "score_integrity_invalid_fixtures": integrity,
        "error_taxonomy_fixture": error_taxonomy,
        "partial_arm_receipt_fixture": partial_arm,
        "runtime_environment_fixture": runtime_environment,
        "preflight_receipt_contract_fixture": preflight_receipt,
        "preflight_partial_redaction_fixture": preflight_partial,
        "elapsed_seconds": time.perf_counter() - started,
        "official_preflight_runs": 0,
        "official_run_runs": 0,
    }


def _linear_starts(length: int, count: int = 64) -> list[int]:
    last = length - base.SEQ_LEN - 1
    if last < 0:
        raise RuntimeError("region shorter than one registered sequence")
    return np.linspace(0, last, num=count, dtype=np.int64).tolist()


def raw_rare_sites(ids: torch.Tensor, heldout_ids: torch.Tensor) -> int:
    return int(
        (
            torch.isin(ids[:-1], heldout_ids)
            & ~torch.isin(ids[1:], heldout_ids)
        ).sum()
    )


def _slice_contract(text: str, ids: torch.Tensor) -> dict:
    specifications = {
        "train": (0, TRAIN_END, "training_and_direct_only"),
        "discovery": (TRAIN_END, DISCOVERY_END, "only_scored_region"),
        "gap": (DISCOVERY_END, GAP_END, "hash_base_rate_calls_zero"),
        "confirmation": (
            GAP_END,
            CONFIRMATION_END,
            "hash_base_rate_calls_zero",
        ),
    }
    result = {}
    for name, (start, end, role) in specifications.items():
        result[name] = {
            "start": start,
            "end": end,
            "characters": end - start,
            "role": role,
            "text_sha256": sha256_bytes(text[start:end].encode("utf-8")),
            "ids_sha256": sha256_bytes(
                ids[start:end].contiguous().numpy().tobytes()
            ),
        }
    return result


def _generation_characters(rows: list[dict]) -> int:
    return sum(
        len(item.get("generated_ids", []))
        for row in rows
        if row.get("output") is not None
        for decoder in ("raw_greedy", "reserved_row_excluded_greedy")
        for item in row["output"].get(decoder, {}).get("prompts", [])
    )


def _atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _runtime_environment_exact(
    preflight_environment: dict, current_environment: dict
) -> bool:
    required = ("torch", "cuda", "device")
    return all(
        preflight_environment.get(key) == current_environment.get(key)
        for key in required
    )


def _preflight_receipt_core_contract(receipt: dict) -> dict:
    checks = receipt.get("preflight_checks")
    arms = receipt.get("arms")
    dry_judge = receipt.get("preflight_dry_judge_receipt")
    integrity = receipt.get("score_integrity_receipt_redacted")
    runtime = receipt.get("runtime_prediction")
    recheck = receipt.get("preflight_run_score_open_recheck_receipt")
    expected_pairs = {(arm, condition) for arm in ARMS for condition in CONDITIONS}
    pairs = (
        [(row.get("arm"), row.get("condition")) for row in arms]
        if isinstance(arms, list)
        else []
    )

    def expected_parameters(row: dict) -> bool:
        if row.get("arm") in {"gdn2", "mean_tied"}:
            expected = (EXPECTED_GDN_TOTAL, EXPECTED_GDN_BODY)
        elif row.get("arm") == "rwkv":
            expected = (EXPECTED_RWKV_TOTAL, EXPECTED_RWKV_BODY)
        else:
            return False
        return (
            row.get("parameters_total"), row.get("parameters_backbone")
        ) == expected

    arm_schema_exact = bool(
        isinstance(arms, list)
        and len(arms) == 6
        and len(set(pairs)) == 6
        and set(pairs) == expected_pairs
        and all(set(row) == SANITIZED_PREFLIGHT_ROW_KEYS for row in arms)
        and all(row.get("seed") == PREFLIGHT_SEED for row in arms)
        and all(expected_parameters(row) for row in arms)
        and all(
            isinstance(row.get("initial_trainable_state_sha256"), str)
            and len(row["initial_trainable_state_sha256"]) == 64
            and isinstance(row.get("direct_contract_schema_sha256"), str)
            and len(row["direct_contract_schema_sha256"]) == 64
            and row.get("direct_activation_gate_pass") is True
            and row.get("one_step_training_completed") is True
            and row.get("discovery_scorer_completed") is True
            and row.get("discovery_unseen_scorer_completed") is True
            and row.get("discovery_bpc") == "REDACTED_UNOPENED"
            and row.get("discovery_unseen_bpc") == "REDACTED_UNOPENED"
            and row.get("output") == "REDACTED_UNOPENED"
            and row.get("output_contract_pass") is True
            and row.get("performance_interpretation_forbidden") is True
            and isinstance(row.get("training_elapsed_seconds"), (int, float))
            and math.isfinite(float(row["training_elapsed_seconds"]))
            for row in arms
        )
    )
    same_initialization = bool(
        arm_schema_exact
        and all(
            next(
                row["initial_trainable_state_sha256"]
                for row in arms
                if row["arm"] == arm and row["condition"] == "true"
            )
            == next(
                row["initial_trainable_state_sha256"]
                for row in arms
                if row["arm"] == arm and row["condition"] == "shuffle"
            )
            for arm in ARMS
        )
    )
    dry_judge_exact = bool(
        isinstance(dry_judge, dict)
        and set(dry_judge)
        == {
            "actual_type_judge_path_completed",
            "registered_check_names",
            "performance_values_used",
            "actual_performance_values_opened",
        }
        and dry_judge.get("actual_type_judge_path_completed") is True
        and dry_judge.get("registered_check_names")
        == sorted(REGISTERED_JUDGE_CHECKS)
        and dry_judge.get("performance_values_used") == "synthetic_only"
        and dry_judge.get("actual_performance_values_opened") is False
    )
    integrity_exact = bool(
        isinstance(integrity, dict)
        and set(integrity) == {"pass", "checks", "token_counts"}
        and integrity.get("pass") is True
        and isinstance(integrity.get("checks"), dict)
        and set(integrity["checks"]) == REGISTERED_SCORE_INTEGRITY_CHECKS
        and all(value is True for value in integrity["checks"].values())
        and integrity.get("token_counts") == "REDACTED_UNOPENED"
    )
    check_set_exact = bool(
        isinstance(checks, dict)
        and set(checks) == REGISTERED_PREFLIGHT_CHECKS
        and all(value is True for value in checks.values())
    )
    recheck_exact = bool(
        isinstance(recheck, dict)
        and set(recheck)
        == {
            "parameter_contract_rechecked",
            "initialization_contract_rechecked",
        }
        and all(value is True for value in recheck.values())
    )
    elapsed = receipt.get("elapsed_seconds")
    runtime_exact = bool(
        isinstance(runtime, dict)
        and runtime.get("pass") is True
        and isinstance(runtime.get("predicted_full_run_seconds"), (int, float))
        and math.isfinite(float(runtime["predicted_full_run_seconds"]))
        and float(runtime["predicted_full_run_seconds"])
        <= RUNTIME_PREDICTION_LIMIT_SECONDS
        and isinstance(elapsed, (int, float))
        and math.isfinite(float(elapsed))
        and float(elapsed) <= PREFLIGHT_TIME_LIMIT_SECONDS
        and runtime.get("preflight_elapsed_seconds_final") == elapsed
    )
    raw_checks = {
        "registered_preflight_check_key_set_and_values_exact": check_set_exact,
        "six_sanitized_arms_schema_exact": arm_schema_exact,
        "true_shuffle_initialization_exact": same_initialization,
        "dry_judge_schema_exact": dry_judge_exact,
        "redacted_score_integrity_schema_exact": integrity_exact,
        "run_score_open_recheck_schema_exact": recheck_exact,
        "runtime_and_final_elapsed_exact": runtime_exact,
        "performance_score_never_opened": receipt.get(
            "performance_score_opened"
        )
        is False
        and receipt.get("performance_score_first_open_unix") is None,
        "no_errors_or_partial_arms": receipt.get("errors") == []
        and receipt.get("partial_arm_receipts") == [],
        "no_gap_or_confirmation_calls": receipt.get("gap_model_calls") == 0
        and receipt.get("confirmation_model_calls") == 0
        and receipt.get("model_score_calls", {}).get("gap", 0) == 0
        and receipt.get("model_score_calls", {}).get("confirmation", 0) == 0,
        "preflight_has_no_judgment": receipt.get("judgment") is None,
    }
    return {"pass": all(raw_checks.values()), "checks": raw_checks}


def _verify_preflight_for_run(
    path: Path,
    frozen_sources: dict[str, str],
    current_environment: dict,
) -> dict:
    if not path.is_file():
        raise RuntimeError(f"registered preflight receipt missing: {path}")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("experiment") != EXPERIMENT or receipt.get("mode") != "preflight":
        raise RuntimeError("preflight experiment/mode mismatch")
    core_contract = _preflight_receipt_core_contract(receipt)
    if receipt.get("status") != "complete" or not core_contract["pass"]:
        raise RuntimeError("preflight receipt is not an exact PASS")
    if receipt.get("performance_score_opened") is not False:
        raise RuntimeError("preflight performance score was marked opened")
    if receipt.get("frozen_source_hashes") != frozen_sources:
        raise RuntimeError("preflight frozen source hashes differ from current run")
    preflight_environment = receipt.get("environment", {})
    if not _runtime_environment_exact(preflight_environment, current_environment):
        raise RuntimeError(
            "preflight torch/cuda/device environment differs from current run"
        )
    runtime = receipt.get("runtime_prediction", {})
    if not runtime.get("pass") or runtime.get("predicted_full_run_seconds", math.inf) > 456:
        raise RuntimeError("preflight full-run prediction gate did not pass")
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "status": receipt["status"],
        "all_preflight_checks": True,
        "preflight_core_contract": core_contract,
        "predicted_full_run_seconds": runtime["predicted_full_run_seconds"],
        "code_card_dependency_hashes_exact": True,
        "preflight_environment": preflight_environment,
        "current_environment": current_environment,
        "torch_cuda_device_exact": True,
    }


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
    parser.add_argument(
        "--preflight-receipt",
        type=Path,
        default=Path("GLIM_78_GDN2_SEPARATE_ERASE_WRITE_PREFLIGHT.json"),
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
        else RUN_TIME_LIMIT_SECONDS
    )
    global_start = time.perf_counter()
    output_path = args.output or Path(
        "GLIM_78_GDN2_SEPARATE_ERASE_WRITE_PREFLIGHT.json"
        if args.mode == "preflight"
        else "GLIM_78_GDN2_SEPARATE_ERASE_WRITE_RESULTS.json"
    )
    results: dict = {
        "experiment": EXPERIMENT,
        "mode": args.mode,
        "status": "running",
        "started_unix": time.time(),
        "performance_interpretation_forbidden": args.mode == "preflight",
        "performance_score_opened": False,
        "performance_score_first_open_unix": None,
        "frozen_source_hashes": frozen_sources,
        "runtime_provenance": {
            "script_path": str(SCRIPT_PATH),
            "script_sha256": sha256_file(SCRIPT_PATH),
            "python_executable": sys.executable,
            "argv": list(sys.argv),
        },
        "arms": [],
        "partial_arm_receipts": [],
        "errors": [],
    }
    internal_rows: list[dict] = []
    trained_states: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    score_calls: dict[str, int] = defaultdict(int)
    current_phase = "input_contract"
    current_arm: str | None = None
    current_condition: str | None = None
    benchmark_elapsed = 0.0
    benchmark_receipts: dict[str, dict] = {}
    preflight_receipt: dict | None = None
    device: torch.device | None = None
    try:
        data_sha = sha256_file(args.data)
        checkpoint_sha = sha256_file(args.checkpoint)
        if data_sha != EXPECTED_DATA_SHA256:
            raise RuntimeError(
                f"data SHA mismatch expected={EXPECTED_DATA_SHA256} actual={data_sha}"
            )
        if checkpoint_sha != EXPECTED_CHECKPOINT_SHA256:
            raise RuntimeError(
                "checkpoint SHA mismatch "
                f"expected={EXPECTED_CHECKPOINT_SHA256} actual={checkpoint_sha}"
            )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type != "cuda":
            raise RuntimeError("GLIM78 preflight/run requires CUDA")
        current_environment = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(device),
        }
        results["environment"] = current_environment
        if args.mode == "run":
            preflight_receipt = _verify_preflight_for_run(
                args.preflight_receipt, frozen_sources, current_environment
            )
            results["accepted_preflight_receipt"] = preflight_receipt
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        table, vocab_chars, checkpoint_metadata = base.load_glim_contract(
            args.checkpoint
        )
        text = base.extract_korean_text(args.data, SOURCE_CHARACTERS)
        if len(text) != SOURCE_CHARACTERS:
            raise RuntimeError("prompt/essay parser returned fewer than 600000 chars")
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
        train_gate_starts = _linear_starts(len(train_ids), 64)
        if len(heldout) != 24:
            raise RuntimeError("GLIM61P holdout count contract changed")
        if raw_rare_sites(discovery_ids, heldout_tensor) < 32:
            raise RuntimeError("discovery has fewer than 32 raw rare sites")
        active_seed = PREFLIGHT_SEED if args.mode == "preflight" else SEED
        shuffled_table, permutation, changed_rate = base.make_frequency_matched_shuffle(
            table, train_ids, vocab_chars, active_seed + 7
        )
        if changed_rate < 0.90:
            raise RuntimeError("frequency-matched shuffle changed under 90 percent")
        rng = np.random.default_rng(active_seed + 11)
        registered_train_starts = rng.integers(
            0,
            len(train_ids) - base.SEQ_LEN - 1,
            size=(base.TRAIN_STEPS, base.BATCH_SIZE),
            dtype=np.int64,
        )
        steps = 1 if args.mode == "preflight" else base.TRAIN_STEPS
        train_starts = registered_train_starts[:steps]
        tables = {"true": table, "shuffle": shuffled_table}
        parameters = parameter_contract(table, active_seed)
        initialization = initialization_contract(table, shuffled_table, active_seed)
        if not parameter_contract_pass(parameters):
            raise RuntimeError(f"parameter contract failed: {parameters}")
        if not initialization_contract_pass(initialization):
            raise RuntimeError(f"initialization contract failed: {initialization}")
        heldout_sha = sha256_bytes(np.asarray(heldout, dtype=np.int64).tobytes())
        regular_sha = sha256_bytes(
            np.asarray(discovery_regular, dtype=np.int64).tobytes()
        )
        rare_sha = sha256_bytes(
            np.asarray(discovery_rare, dtype=np.int64).tobytes()
        )
        true_table_sha = tensor_map_sha256([("GLIM58", table)])
        shuffle_table_sha = tensor_map_sha256([("GLIM58", shuffled_table)])
        results["contract"] = {
            "data_path": str(args.data.resolve()),
            "data_sha256": data_sha,
            "data_parser": "GLIM61P prompt/essay JSONL parser exact",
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
            "gradient_clip": 1.0,
            "autocast_enabled_all_arms": False,
            "tf32_enabled": False,
            "active_seed": active_seed,
            "official_seed": SEED,
            "preflight_seed": PREFLIGHT_SEED,
            "arms": list(ARMS),
            "conditions": list(CONDITIONS),
            "frame_width": int(table.shape[1]),
            "vocab_size": len(vocab_chars) + 1,
            "slices": _slice_contract(text, ids),
            "heldout_contract": {
                "authority": (
                    "GLIM61P choose_holdouts/make_batch/make_eval_batch/"
                    "build_eval_starts/evaluate_bpc"
                ),
                "selection": (
                    "Hangul train>=20 discovery>=3 sorted by "
                    "(train_count,-discovery_count,token_id), first24"
                ),
                "ids": heldout,
                "ids_sha256": heldout_sha,
                "regular_starts_sha256": regular_sha,
                "rare_starts_sha256": rare_sha,
                "same_ids_and_starts_for_all_six_arms": True,
                "discovery_raw_rare_sites": raw_rare_sites(
                    discovery_ids, heldout_tensor
                ),
                "post_score_selection_count": 0,
            },
            "table_contract": {
                "true_table_sha256": true_table_sha,
                "true_table_same_for_three_bodies": True,
                "shuffle_table_sha256": shuffle_table_sha,
                "single_shared_shuffle_table_for_three_bodies": True,
                "single_shared_permutation_sha256": sha256_bytes(
                    permutation.numpy().tobytes()
                ),
                "shuffle_changed_used_row_rate": changed_rate,
            },
            "gap_hash_and_base_rate_only": {
                "rare_raw_sites": raw_rare_sites(gap_ids, heldout_tensor),
                "model_calls": 0,
            },
            "confirmation_hash_and_base_rate_only": {
                "rare_raw_sites": raw_rare_sites(
                    confirmation_ids, heldout_tensor
                ),
                "model_calls": 0,
            },
            "registered_train_starts_sha256": sha256_bytes(
                registered_train_starts.tobytes()
            ),
            "active_train_starts_sha256": sha256_bytes(train_starts.tobytes()),
            "train_gate_starts_sha256": sha256_bytes(
                np.asarray(train_gate_starts, dtype=np.int64).tobytes()
            ),
            "parameter_contract": parameters,
            "initialization_contract": initialization,
            "prompts": list(PROMPTS),
            "prompts_sha256": PROMPTS_SHA256,
            "prompt_exactly_matches_glim77": tuple(PROMPTS) == tuple(harness77.PROMPTS),
        }
        if args.mode == "preflight":
            current_phase = "complete_step_runtime_benchmark"
            benchmark_started = time.perf_counter()
            for arm_name in ARMS:
                for condition in CONDITIONS:
                    check_deadline(global_start, f"benchmark/{arm_name}/{condition}")
                    benchmark_receipts[f"{arm_name}/{condition}"] = (
                        benchmark_complete_train_step(
                            arm_name,
                            tables[condition],
                            train_ids,
                            train_starts[0],
                            heldout_tensor,
                            device,
                            active_seed,
                        )
                    )
            benchmark_elapsed = time.perf_counter() - benchmark_started
            results["complete_train_step_benchmarks"] = benchmark_receipts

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
                except ArmExecutionFailure as exc:
                    internal_rows.append(exc.payload)
                    raise
                internal_rows.append(row)
                trained_states[(arm_name, condition)] = state

        exact_six = len(internal_rows) == 6 and len(
            {(row["arm"], row["condition"]) for row in internal_rows}
        ) == 6
        if not exact_six:
            raise RuntimeError("six exact unique arm/condition rows missing")
        initial_sha_exact = all(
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
        if not initial_sha_exact:
            raise RuntimeError("true/shuffle initial trainable SHA mismatch")

        if args.mode == "run":
            failing = [
                row for row in internal_rows if not raw_direct_and_learning_pass(row)
            ]
            if failing:
                current_arm = failing[0]["arm"]
                current_condition = failing[0]["condition"]
                raise LearningGateFailure(
                    f"direct/60-step/replay gate failed: {current_arm}/{current_condition}"
                )
            if score_calls["gap"] != 0 or score_calls["confirmation"] != 0:
                raise RuntimeError("gap/confirmation calls nonzero before score open")
            results["score_open_gate_receipt"] = {
                "six_exact_unique_rows": exact_six,
                "all_direct_and_learning_gates": True,
                "true_shuffle_initial_trainable_sha_exact": initial_sha_exact,
                "parameter_contract_rechecked": parameter_contract_pass(
                    parameter_contract(table, active_seed)
                ),
                "initialization_contract_rechecked": initialization_contract_pass(
                    initialization_contract(table, shuffled_table, active_seed)
                ),
                "accepted_preflight_receipt": preflight_receipt,
                "gap_model_calls_before_open": score_calls["gap"],
                "confirmation_model_calls_before_open": score_calls["confirmation"],
            }
            if not all(
                value is True
                for key, value in results["score_open_gate_receipt"].items()
                if key
                in {
                    "six_exact_unique_rows",
                    "all_direct_and_learning_gates",
                    "true_shuffle_initial_trainable_sha_exact",
                    "parameter_contract_rechecked",
                    "initialization_contract_rechecked",
                }
            ):
                raise RuntimeError("score-open gate recheck failed")
            results["performance_score_opened"] = True
            results["performance_score_first_open_unix"] = time.time()
        else:
            if not all(row["direct_activation_gate_pass"] for row in internal_rows):
                raise RuntimeError("preflight six-arm direct gate not complete")
            preflight_recheck = {
                "parameter_contract_rechecked": parameter_contract_pass(
                    parameter_contract(table, active_seed)
                ),
                "initialization_contract_rechecked": initialization_contract_pass(
                    initialization_contract(table, shuffled_table, active_seed)
                ),
            }
            results["preflight_run_score_open_recheck_receipt"] = preflight_recheck
            if not all(value is True for value in preflight_recheck.values()):
                raise RuntimeError("preflight run score-open recheck path failed")

        current_phase = "discovery_scoring"
        current_arm = current_condition = None
        scoring_started = time.perf_counter()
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
        scoring_elapsed = time.perf_counter() - scoring_started
        integrity = require_score_integrity(internal_rows, unseen_minimum=32)

        if args.mode == "run":
            results["score_integrity_receipt"] = integrity
            results["arms"] = internal_rows
            results["judgment"] = judge(internal_rows)
            results["status"] = "complete"
        else:
            dry_judge = surrogate_judge_receipt(internal_rows)
            elapsed_now = time.perf_counter() - global_start
            measured_one_step = sum(
                float(row["training"]["elapsed_seconds"])
                for row in internal_rows
                if isinstance(row.get("training"), dict)
            )
            fixed_seconds = max(
                0.0, elapsed_now - benchmark_elapsed - measured_one_step
            )
            medians = {
                key: value["median_seconds"]
                for key, value in benchmark_receipts.items()
            }
            predicted = RUNTIME_SAFETY_FACTOR * (
                fixed_seconds + base.TRAIN_STEPS * sum(medians.values())
            )
            runtime_prediction = {
                "benchmark_elapsed_excluded_seconds": benchmark_elapsed,
                "measured_one_step_training_excluded_seconds": measured_one_step,
                "fixed_seconds": fixed_seconds,
                "six_arm_complete_train_step_medians": medians,
                "formula": "1.35*(fixed+60*sum(six_complete_step_medians))",
                "safety_factor": RUNTIME_SAFETY_FACTOR,
                "predicted_full_run_seconds": predicted,
                "registered_limit_seconds": RUNTIME_PREDICTION_LIMIT_SECONDS,
                "preflight_elapsed_seconds": elapsed_now,
                "preflight_limit_seconds": PREFLIGHT_TIME_LIMIT_SECONDS,
                "pass": predicted <= RUNTIME_PREDICTION_LIMIT_SECONDS
                and elapsed_now <= PREFLIGHT_TIME_LIMIT_SECONDS,
            }
            results["runtime_prediction"] = runtime_prediction
            sanitized = sanitize_preflight_rows(internal_rows)
            preflight_checks = {
                "six_actual_type_arms_completed": len(sanitized) == 6,
                "six_direct_gates_before_discovery": all(
                    row["direct_activation_gate_pass"] for row in sanitized
                ),
                "six_one_step_training_completed": all(
                    row["one_step_training_completed"] for row in sanitized
                ),
                "actual_full_discovery_scorers_completed": integrity["pass"],
                "raw_and_masked_output_contracts": all(
                    row["output_contract_pass"] for row in sanitized
                ),
                "surrogate_judge_path_completed": dry_judge[
                    "actual_type_judge_path_completed"
                ],
                "runtime_prediction_pass": runtime_prediction["pass"],
                "parameter_contract": parameter_contract_pass(parameters),
                "initialization_contract": initialization_contract_pass(
                    initialization
                ),
                "true_shuffle_initial_trainable_sha_exact": initial_sha_exact,
                "run_score_open_recheck_path_completed": all(
                    value is True for value in preflight_recheck.values()
                ),
                "performance_score_remained_unopened": not results[
                    "performance_score_opened"
                ],
                "gap_model_calls_zero": score_calls["gap"] == 0,
                "confirmation_model_calls_zero": score_calls["confirmation"] == 0,
                "final_receipt_elapsed_within_limit": elapsed_now
                <= PREFLIGHT_TIME_LIMIT_SECONDS,
            }
            results["arms"] = sanitized
            results["preflight_dry_judge_receipt"] = dry_judge
            results["score_integrity_receipt_redacted"] = {
                "pass": integrity["pass"],
                "checks": integrity["checks"],
                "token_counts": "REDACTED_UNOPENED",
            }
            results["preflight_checks"] = preflight_checks
            results["scoring_elapsed_seconds"] = scoring_elapsed
            if not all(preflight_checks.values()):
                raise RuntimeError("preflight contract failed")
            results["status"] = "complete"
    except Exception as exc:
        classification = classify_failure(
            args.mode, exc, current_arm, current_condition
        )
        if isinstance(exc, DirectGateFailure) and exc.payload is not None:
            if not any(
                row.get("arm") == exc.payload.get("arm")
                and row.get("condition") == exc.payload.get("condition")
                for row in internal_rows
            ):
                internal_rows.append(exc.payload)
            results["partial_arm_receipts"].append(
                sanitize_preflight_partial_row(exc.payload)
                if args.mode == "preflight"
                else exc.payload
            )
        if isinstance(exc, ArmExecutionFailure):
            if not any(
                row.get("arm") == exc.payload.get("arm")
                and row.get("condition") == exc.payload.get("condition")
                for row in internal_rows
            ):
                internal_rows.append(exc.payload)
            results["partial_arm_receipts"].append(
                sanitize_preflight_partial_row(exc.payload)
                if args.mode == "preflight"
                else exc.payload
            )
        root_cause = exc.cause if isinstance(exc, ArmExecutionFailure) else exc
        results["errors"].append(
            {
                "phase": current_phase,
                "arm": current_arm,
                "condition": current_condition,
                "type": type(exc).__name__,
                "message": str(exc),
                "root_cause_type": type(root_cause).__name__,
                "root_cause_message": str(root_cause),
                "classification": classification,
            }
        )
        results["status"] = classification
        registered_decision = (
            "STOP_GDN2_D15_DV60_NO_CONV_FAMILY"
            if classification == "VALID_CANDIDATE_GATE_FAIL_CLOSE_FAMILY"
            else classification
        )
        results["judgment"] = {
            "decision": registered_decision,
            "authorize_glim79": False,
            "family_closed": classification
            == "VALID_CANDIDATE_GATE_FAIL_CLOSE_FAMILY",
            "performance_score_opened": results["performance_score_opened"],
        }
        results["arms"] = (
            sanitize_preflight_rows(internal_rows)
            if args.mode == "preflight"
            else internal_rows
        )

    training_characters = sum(
        int(row.get("training", {}).get("characters", 0))
        for row in internal_rows
        if isinstance(row.get("training"), dict)
    )
    evaluation_characters = sum(
        int(row.get(field, 0))
        for row in internal_rows
        for field in (
            "initial_train_gate_tokens",
            "final_train_gate_tokens",
            "discovery_tokens",
            "discovery_unseen_tokens",
        )
    )
    training_peak_gpu = max(
        (
            int(row.get("training", {}).get("gpu_peak_bytes", 0))
            for row in internal_rows
            if isinstance(row.get("training"), dict)
        ),
        default=0,
    )
    benchmark_peak_gpu = max(
        (
            int(receipt.get("gpu_peak_bytes", 0))
            for receipt in benchmark_receipts.values()
        ),
        default=0,
    )
    scoring_tail_peak_gpu = (
        int(torch.cuda.max_memory_allocated(device))
        if device is not None and device.type == "cuda"
        else 0
    )
    peak_gpu = max(training_peak_gpu, benchmark_peak_gpu, scoring_tail_peak_gpu)
    results["model_score_calls"] = dict(score_calls)
    results["gap_model_calls"] = score_calls["gap"]
    results["confirmation_model_calls"] = score_calls["confirmation"]
    results["cost_ledger"] = {
        "wall_clock_seconds": None,
        "training_characters": training_characters,
        "evaluation_characters": evaluation_characters,
        "generation_characters_internal": _generation_characters(internal_rows),
        "actual_model_score_calls": sum(score_calls.values()),
        "model_score_calls_by_region": dict(score_calls),
        "gap_model_calls": score_calls["gap"],
        "confirmation_model_calls": score_calls["confirmation"],
        "gpu_peak_bytes": peak_gpu,
        "gpu_peak_components": {
            "training_arms_max": training_peak_gpu,
            "preflight_benchmarks_max": benchmark_peak_gpu,
            "post_last_reset_scoring_and_generation": scoring_tail_peak_gpu,
        },
        "complete_train_step_benchmarks": benchmark_receipts,
        "runtime_prediction": results.get("runtime_prediction"),
        "hardware": results.get("environment", {}).get("device"),
        "completion_status": results["status"],
        "registered_verdict": results.get("judgment", {}).get("decision"),
        "argv": list(sys.argv),
        "agents_total_in_branch": "not exposed to experiment process",
        "tool_calls_inside_experiment": 0,
        "llm_token_counts": "not exposed to experiment process",
        "external_pretrained_model_calls": 0,
        "audit_grade": "1_one_seed_direct_probe",
    }
    final_elapsed = time.perf_counter() - global_start
    results["elapsed_seconds"] = final_elapsed
    results["finished_unix"] = time.time()
    results["cost_ledger"]["wall_clock_seconds"] = final_elapsed
    if args.mode == "preflight" and "runtime_prediction" in results:
        within_limit = final_elapsed <= PREFLIGHT_TIME_LIMIT_SECONDS
        results["runtime_prediction"][
            "preflight_elapsed_seconds_final"
        ] = final_elapsed
        results["runtime_prediction"]["pass"] = bool(
            results["runtime_prediction"].get("pass") and within_limit
        )
        if "preflight_checks" in results:
            results["preflight_checks"][
                "final_receipt_elapsed_within_limit"
            ] = within_limit
            results["preflight_checks"]["runtime_prediction_pass"] = results[
                "runtime_prediction"
            ]["pass"]
        if results["status"] == "complete":
            core_contract = _preflight_receipt_core_contract(results)
            results["preflight_final_core_contract"] = core_contract
            if not core_contract["pass"]:
                results["status"] = "PREFLIGHT_BLOCKED_NO_VERDICT"
                results["errors"].append(
                    {
                        "phase": "final_preflight_receipt_validation",
                        "arm": None,
                        "condition": None,
                        "type": "RuntimeError",
                        "message": "final preflight receipt core contract failed",
                        "root_cause_type": "RuntimeError",
                        "root_cause_message": json.dumps(
                            core_contract, ensure_ascii=False, sort_keys=True
                        ),
                        "classification": "PREFLIGHT_BLOCKED_NO_VERDICT",
                    }
                )
                results["judgment"] = {
                    "decision": "PREFLIGHT_BLOCKED_NO_VERDICT",
                    "authorize_glim79": False,
                    "family_closed": False,
                    "performance_score_opened": False,
                }
    if (
        args.mode == "run"
        and results["status"] == "complete"
        and final_elapsed > RUN_TIME_LIMIT_SECONDS
    ):
        results["status"] = "BUDGET_LIMITED_NO_VERDICT"
        results["errors"].append(
            {
                "phase": "final_run_receipt_validation",
                "arm": None,
                "condition": None,
                "type": "TimeoutError",
                "message": "final run wall clock exceeded 600 seconds",
                "root_cause_type": "TimeoutError",
                "root_cause_message": "final run wall clock exceeded 600 seconds",
                "classification": "BUDGET_LIMITED_NO_VERDICT",
            }
        )
        results["judgment"] = {
            "decision": "BUDGET_LIMITED_NO_VERDICT",
            "authorize_glim79": False,
            "family_closed": False,
            "performance_score_opened": results["performance_score_opened"],
        }
    results["cost_ledger"]["completion_status"] = results["status"]
    results["cost_ledger"]["registered_verdict"] = results.get(
        "judgment", {}
    ).get("decision")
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
