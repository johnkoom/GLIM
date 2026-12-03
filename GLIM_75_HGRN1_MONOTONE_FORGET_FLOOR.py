#!/usr/bin/env python3
"""GLIM75: one-seed direct probe of the HGRN1 monotone forget floor.

The default command runs CPU-only mathematical and scorer self-tests.  The
registered CUDA preflight and run modes are intentionally explicit.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import math
import platform
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_61P_BACKBONE_TOURNAMENT as base


EXPERIMENT = "GLIM_75_HGRN1_MONOTONE_FORGET_FLOOR"
CARD_PATH = Path("GLIM_75_HGRN1_MONOTONE_FORGET_FLOOR_CARD.md")
EXPECTED_CARD_SHA256 = "536039f2a912d2d2189938b2ca9f3e4bc76e6b277d766ca5c7c9b898239cc472"
ARMS = ("rwkv", "hgrn_no_floor", "hgrn_monotone")
CONDITIONS = ("true", "shuffle")
SEED = 75_001
SHARED_INIT_SEED = SEED + 100_000
HGRN_STATE = 55
OUTPUT_CHARACTERS = 48
TIME_LIMIT_SECONDS = 570.0
SCAN_F32_FORWARD_ATOL = 5e-5
SCAN_F32_GRADIENT_ATOL = 5e-4
MODEL_F32_LOGIT_ATOL = 5e-5
MODEL_F32_LOSS_ATOL = 1e-6
MODEL_F32_GRADIENT_ATOL = 5e-4
MODEL_F32_STEP_ATOL = 5e-5
PROMPTS = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "옛날 어느 작은 마을에",
)
EXPECTED_JUDGE_CHECKS = {
    "all_direct_and_learning_gates",
    "validation_better_than_no_floor_by_0.02",
    "validation_better_than_rwkv_by_0.02",
    "unseen_better_than_no_floor_by_0.02",
    "unseen_better_than_rwkv_by_0.02",
    "shuffle_gap_better_than_rwkv_by_0.02",
    "monotone_absolute_shuffle_gap_at_least_0.02",
    "repetition_not_worse_than_no_floor",
    "prompt4gram_not_worse_than_no_floor",
    "repetition_not_worse_than_rwkv",
    "prompt4gram_not_worse_than_rwkv",
}


class DirectGateFailure(RuntimeError):
    """A registered scientific direct/learning gate failed validly."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_frozen_card() -> str:
    if not CARD_PATH.is_file():
        raise RuntimeError(f"registered card is missing: {CARD_PATH.resolve()}")
    actual = sha256_bytes(CARD_PATH.read_bytes())
    if actual != EXPECTED_CARD_SHA256:
        raise RuntimeError(
            "registered card SHA256 mismatch before data/CUDA access: "
            f"expected={EXPECTED_CARD_SHA256} actual={actual}"
        )
    return actual


def exclusive_layer_floors(gamma_logits: torch.Tensor) -> torch.Tensor:
    """Official HGRN1 softmax plus exclusive cumsum across layers."""

    probabilities = torch.softmax(gamma_logits, dim=0)
    zero = torch.zeros_like(probabilities[:1])
    if probabilities.shape[0] == 1:
        return zero
    return torch.cat((zero, torch.cumsum(probabilities[:-1], dim=0)), dim=0)


def complex_affine_scan_parallel(
    candidate_real: torch.Tensor,
    candidate_imag: torch.Tensor,
    decay: torch.Tensor,
    theta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inclusive Hillis-Steele scan for h_t=a_t*h_(t-1)+b_t."""

    if candidate_real.shape != candidate_imag.shape or candidate_real.shape != decay.shape:
        raise ValueError("candidate and decay tensors must have the same [B,T,S] shape")
    if theta.shape != (candidate_real.shape[-1],):
        raise ValueError("theta must have shape [S]")
    cosine = torch.cos(theta).view(1, 1, -1)
    sine = torch.sin(theta).view(1, 1, -1)
    a_real = decay * cosine
    a_imag = decay * sine
    tied_input = 1.0 - decay
    b_real = tied_input * candidate_real
    b_imag = tied_input * candidate_imag
    length = candidate_real.shape[1]
    shift = 1
    while shift < length:
        identity_real = torch.ones_like(a_real[:, :shift])
        identity_imag = torch.zeros_like(a_imag[:, :shift])
        zero_real = torch.zeros_like(b_real[:, :shift])
        zero_imag = torch.zeros_like(b_imag[:, :shift])
        left_a_real = torch.cat((identity_real, a_real[:, :-shift]), dim=1)
        left_a_imag = torch.cat((identity_imag, a_imag[:, :-shift]), dim=1)
        left_b_real = torch.cat((zero_real, b_real[:, :-shift]), dim=1)
        left_b_imag = torch.cat((zero_imag, b_imag[:, :-shift]), dim=1)
        composed_b_real = (
            b_real + a_real * left_b_real - a_imag * left_b_imag
        )
        composed_b_imag = (
            b_imag + a_real * left_b_imag + a_imag * left_b_real
        )
        composed_a_real = a_real * left_a_real - a_imag * left_a_imag
        composed_a_imag = a_real * left_a_imag + a_imag * left_a_real
        a_real, a_imag = composed_a_real, composed_a_imag
        b_real, b_imag = composed_b_real, composed_b_imag
        shift *= 2
    return b_real, b_imag


def complex_affine_scan_sequential(
    candidate_real: torch.Tensor,
    candidate_imag: torch.Tensor,
    decay: torch.Tensor,
    theta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Small exact-order reference used only by the self-test."""

    state_real = torch.zeros_like(candidate_real[:, 0])
    state_imag = torch.zeros_like(candidate_imag[:, 0])
    cosine = torch.cos(theta).view(1, -1)
    sine = torch.sin(theta).view(1, -1)
    outputs_real = []
    outputs_imag = []
    for index in range(candidate_real.shape[1]):
        lam = decay[:, index]
        a_real = lam * cosine
        a_imag = lam * sine
        next_real = (
            a_real * state_real
            - a_imag * state_imag
            + (1.0 - lam) * candidate_real[:, index]
        )
        next_imag = (
            a_real * state_imag
            + a_imag * state_real
            + (1.0 - lam) * candidate_imag[:, index]
        )
        outputs_real.append(next_real)
        outputs_imag.append(next_imag)
        state_real, state_imag = next_real, next_imag
    return torch.stack(outputs_real, dim=1), torch.stack(outputs_imag, dim=1)


class HGRN1TimeMixing(nn.Module):
    """Official HGRN1 complex recurrence with a parameter-matched state width."""

    def __init__(self, scan_backend: str = "parallel") -> None:
        super().__init__()
        if scan_backend not in {"parallel", "sequential_reference"}:
            raise ValueError(scan_backend)
        self.scan_backend = scan_backend
        self.input_proj = nn.Linear(base.HIDDEN, 2 * HGRN_STATE, bias=True)
        self.forget_proj = nn.Linear(base.HIDDEN, HGRN_STATE, bias=True)
        self.output_gate = nn.Linear(base.HIDDEN, 2 * HGRN_STATE, bias=True)
        self.output_norm = nn.LayerNorm(2 * HGRN_STATE)
        self.output_proj = nn.Linear(2 * HGRN_STATE, base.HIDDEN, bias=True)
        frequencies = 10_000.0 ** (
            -2.0 / HGRN_STATE * torch.arange(HGRN_STATE, dtype=torch.float32)
        )
        self.theta = nn.Parameter(frequencies)
        self.last_diagnostics: dict[str, torch.Tensor] = {}

    def forward(
        self,
        x: torch.Tensor,
        lower_bound: torch.Tensor,
        collect_diagnostics: bool = False,
    ) -> torch.Tensor:
        projected = F.silu(self.input_proj(x))
        paired = projected.view(*projected.shape[:-1], HGRN_STATE, 2)
        candidate_real = paired[..., 0]
        candidate_imag = paired[..., 1]
        mu = torch.sigmoid(self.forget_proj(x))
        floor = lower_bound.view(1, 1, HGRN_STATE).to(dtype=mu.dtype)
        decay = floor + (1.0 - floor) * mu
        scan = (
            complex_affine_scan_parallel
            if self.scan_backend == "parallel"
            else complex_affine_scan_sequential
        )
        state_real, state_imag = scan(
            candidate_real,
            candidate_imag,
            decay,
            self.theta.to(dtype=x.dtype),
        )
        state = torch.cat((state_real, state_imag), dim=-1)
        gate = F.silu(self.output_gate(x))
        output = self.output_proj(self.output_norm(state) * gate)
        if collect_diagnostics:
            state_change = (
                (state[:, 1:] - state[:, :-1]).abs().mean()
                if state.shape[1] > 1
                else state.abs().mean()
            )
            output_change = (
                (output[:, 1:] - output[:, :-1]).abs().mean()
                if output.shape[1] > 1
                else output.abs().mean()
            )
            # Keep diagnostics on-device.  Only direct_activation_probe is
            # allowed to synchronize and convert them to Python scalars.
            self.last_diagnostics = {
                "decay_min": decay.detach().min(),
                "decay_max": decay.detach().max(),
                "state_temporal_change_mean_abs": state_change.detach(),
                "output_temporal_change_mean_abs": output_change.detach(),
            }
        else:
            self.last_diagnostics = {}
        return output


class HGRN1Block(nn.Module):
    def __init__(self, scan_backend: str = "parallel") -> None:
        super().__init__()
        self.norm2 = nn.LayerNorm(base.HIDDEN)
        self.time_mix = HGRN1TimeMixing(scan_backend=scan_backend)
        self.channel_mix = nn.Sequential(
            nn.Linear(base.HIDDEN, base.HIDDEN * 4),
            nn.GELU(),
            nn.Linear(base.HIDDEN * 4, base.HIDDEN),
        )

    def forward(
        self,
        x: torch.Tensor,
        lower_bound: torch.Tensor,
        collect_diagnostics: bool = False,
    ) -> torch.Tensor:
        # HGRU already owns the official post-recurrence LayerNorm.  Keeping a
        # second pre-HGRU norm would double-normalize this branch and add 384
        # unregistered parameters across two layers.
        x = x + self.time_mix(x, lower_bound, collect_diagnostics)
        return x + self.channel_mix(self.norm2(x))


class HGRN1Backbone(nn.Module):
    def __init__(
        self, monotone_floor: bool, scan_backend: str = "parallel"
    ) -> None:
        super().__init__()
        self.monotone_floor = monotone_floor
        self.collect_diagnostics = False
        self.gamma_logits = nn.Parameter(torch.zeros(base.LAYERS, HGRN_STATE))
        self.blocks = nn.ModuleList(
            [HGRN1Block(scan_backend=scan_backend) for _ in range(base.LAYERS)]
        )

    def layer_floors(self) -> torch.Tensor:
        if self.monotone_floor:
            return exclusive_layer_floors(self.gamma_logits)
        return torch.zeros_like(self.gamma_logits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        floors = self.layer_floors()
        for layer_index, block in enumerate(self.blocks):
            x = block(x, floors[layer_index], self.collect_diagnostics)
        return x


class GLIM75Model(nn.Module):
    def __init__(
        self,
        table: torch.Tensor,
        arm_name: str,
        scan_backend: str = "parallel",
    ) -> None:
        super().__init__()
        self.arm_name = arm_name
        self.projection = base.GLIMProjection(table)
        if arm_name == "rwkv":
            self.backbone: nn.Module = base.RWKVBackbone()
        elif arm_name == "hgrn_no_floor":
            self.backbone = HGRN1Backbone(
                monotone_floor=False, scan_backend=scan_backend
            )
        elif arm_name == "hgrn_monotone":
            self.backbone = HGRN1Backbone(
                monotone_floor=True, scan_backend=scan_backend
            )
        else:
            raise ValueError(arm_name)
        self.head = nn.Linear(base.HIDDEN, table.shape[0])
        self.reset_shared_parameters()

    def reset_shared_parameters(self) -> None:
        generator = torch.Generator(device="cpu").manual_seed(SHARED_INIT_SEED)
        nn.init.xavier_uniform_(self.projection.linear.weight, generator=generator)
        nn.init.zeros_(self.projection.linear.bias)
        nn.init.ones_(self.projection.norm.weight)
        nn.init.zeros_(self.projection.norm.bias)
        nn.init.xavier_uniform_(self.head.weight, generator=generator)
        nn.init.zeros_(self.head.bias)

    def hidden(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        projected = self.projection(token_ids)
        return projected, self.backbone(projected)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        _, hidden = self.hidden(token_ids)
        return self.head(hidden)


def gradient_norm(parameters: Iterable[nn.Parameter]) -> float:
    square_sum = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            square_sum += float(parameter.grad.detach().float().square().sum().cpu())
    return math.sqrt(square_sum)


def direct_activation_probe(
    model: GLIM75Model,
    train_ids: torch.Tensor,
    starts: np.ndarray,
    heldout_ids: torch.Tensor,
    device: torch.device,
) -> dict:
    model.train()
    x, y = base.make_batch(train_ids, starts.tolist(), heldout_ids, device)
    model.zero_grad(set_to_none=True)
    hgrn_backbone = (
        model.backbone if isinstance(model.backbone, HGRN1Backbone) else None
    )
    if hgrn_backbone is not None:
        hgrn_backbone.collect_diagnostics = True
    try:
        projected, hidden = model.hidden(x)
    finally:
        if hgrn_backbone is not None:
            hgrn_backbone.collect_diagnostics = False
    logits = model.head(hidden)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100
    )
    loss.backward()
    body_grad = gradient_norm(model.backbone.parameters())
    result = {
        "loss_bpc": float(loss.detach().cpu()) / math.log(2.0),
        "activation_delta_mean_abs": float(
            (hidden - projected).detach().abs().mean().cpu()
        ),
        "backbone_grad_norm": body_grad,
        "finite": bool(torch.isfinite(loss).item() and math.isfinite(body_grad)),
        "input_dtype": str(x.dtype),
        "input_container": "list[int] -> torch.long tensor",
        "frame_width": int(model.projection.struct_table.shape[1]),
    }
    if hgrn_backbone is not None:
        floors = hgrn_backbone.layer_floors()
        gamma_grad = gradient_norm((hgrn_backbone.gamma_logits,))
        forget_parameters = (
            parameter
            for block in hgrn_backbone.blocks
            for parameter in block.time_mix.forget_proj.parameters()
        )
        diagnostics = [
            {
                key: float(value.cpu())
                for key, value in block.time_mix.last_diagnostics.items()
            }
            for block in hgrn_backbone.blocks
        ]
        floor_differences = floors[1:] - floors[:-1]
        monotone_exact = bool(
            torch.equal(floors[0], torch.zeros_like(floors[0]))
            and torch.all(floors >= 0).item()
            and torch.all(floors < 1).item()
            and (
                floor_differences.numel() == 0
                or torch.all(floor_differences >= 0).item()
            )
        )
        result["hgrn"] = {
            "monotone_floor_enabled": hgrn_backbone.monotone_floor,
            "layer_floor_min": [
                float(row.detach().min().cpu()) for row in floors
            ],
            "layer_floor_max": [
                float(row.detach().max().cpu()) for row in floors
            ],
            "monotone_exact": monotone_exact,
            "gamma_grad_norm": gamma_grad,
            "forget_grad_norm": gradient_norm(forget_parameters),
            "minimum_state_change": min(
                item["state_temporal_change_mean_abs"] for item in diagnostics
            ),
            "minimum_output_change": min(
                item["output_temporal_change_mean_abs"] for item in diagnostics
            ),
            "layers": diagnostics,
        }
    model.zero_grad(set_to_none=True)
    return result


def direct_activation_pass(arm_name: str, direct: dict) -> bool:
    common = bool(
        direct["finite"]
        and direct["input_dtype"] == "torch.int64"
        and direct["frame_width"] == 58
        and direct["activation_delta_mean_abs"] > 1e-4
        and direct["backbone_grad_norm"] > 1e-6
    )
    if arm_name == "rwkv":
        return common
    hgrn = direct["hgrn"]
    hgrn_common = bool(
        hgrn["forget_grad_norm"] > 1e-6
        and hgrn["minimum_state_change"] > 1e-6
        and hgrn["minimum_output_change"] > 1e-6
    )
    if arm_name == "hgrn_monotone":
        return bool(
            common
            and hgrn_common
            and hgrn["monotone_exact"]
            and hgrn["gamma_grad_norm"] > 1e-6
        )
    return bool(common and hgrn_common and hgrn["gamma_grad_norm"] == 0.0)


def check_deadline(global_start: float, stage: str) -> None:
    elapsed = time.perf_counter() - global_start
    if elapsed > TIME_LIMIT_SECONDS:
        raise TimeoutError(
            f"global {TIME_LIMIT_SECONDS:.0f} second deadline reached during {stage}; "
            f"elapsed={elapsed:.6f}"
        )


@torch.no_grad()
def evaluate_bpc_with_deadline(
    model: GLIM75Model,
    raw_ids: torch.Tensor,
    starts: list[int],
    heldout_ids: torch.Tensor,
    device: torch.device,
    rare_only: bool,
    global_start: float,
    stage: str,
    batch_size: int = 16,
) -> tuple[float, int]:
    model.eval()
    loss_sum = 0.0
    count = 0
    for offset in range(0, len(starts), batch_size):
        check_deadline(global_start, f"{stage}/batch_{offset // batch_size}")
        batch_starts = starts[offset : offset + batch_size]
        x, y, rare_mask = base.make_eval_batch(
            raw_ids, batch_starts, heldout_ids, device
        )
        logits = model(x)
        losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            y.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(y)
        mask = rare_mask if rare_only else y.ne(-100)
        loss_sum += float(losses[mask].sum().cpu())
        count += int(mask.sum().cpu())
        check_deadline(global_start, f"{stage}/batch_{offset // batch_size}_done")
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
    trigrams = [tuple(ids[index : index + 3]) for index in range(max(0, len(ids) - 2))]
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
    model: GLIM75Model,
    prompt: str,
    vocab_chars: str,
    device: torch.device,
    exclude_reserved_row: bool,
    global_start: float,
) -> dict:
    char_to_id = {character: index + 1 for index, character in enumerate(vocab_chars)}
    ids = [char_to_id.get(character, 0) for character in prompt]
    generated: list[int] = []
    model.eval()
    for output_index in range(OUTPUT_CHARACTERS):
        check_deadline(
            global_start,
            f"generation/{prompt}/{exclude_reserved_row}/{output_index}",
        )
        context = ids[-base.SEQ_LEN :]
        x = torch.tensor(context, dtype=torch.long, device=device).unsqueeze(0)
        next_id = choose_next_id(model(x)[0, -1], exclude_reserved_row)
        ids.append(next_id)
        generated.append(next_id)
    check_deadline(global_start, f"generation/{prompt}/{exclude_reserved_row}/done")
    return {
        "prompt": prompt,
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
            np.mean([item["trigram_repetition_rate"] for item in generations])
        ),
        "mean_unique_character_ratio": float(
            np.mean([item["unique_character_ratio"] for item in generations])
        ),
        "mean_valid_character_ratio": float(
            np.mean([item["valid_character_ratio"] for item in generations])
        ),
        "mean_pairwise_4gram_jaccard": float(np.mean(overlaps)),
        "exact_duplicate_pair_rate": float(
            np.mean(
                [
                    left["generated_ids"] == right["generated_ids"]
                    for left, right in itertools.combinations(generations, 2)
                ]
            )
        ),
    }


@torch.no_grad()
def evaluate_output(
    model: GLIM75Model,
    vocab_chars: str,
    device: torch.device,
    global_start: float,
) -> dict:
    raw = [
        generate_one(model, prompt, vocab_chars, device, False, global_start)
        for prompt in PROMPTS
    ]
    masked = [
        generate_one(model, prompt, vocab_chars, device, True, global_start)
        for prompt in PROMPTS
    ]
    return {
        "raw_greedy": summarize_generations(raw),
        "reserved_row_excluded_greedy": summarize_generations(masked),
        "primary_output_contract": "reserved output row 0 excluded for all arms",
    }


def parameter_contract(table: torch.Tensor) -> dict:
    models = {}
    for arm_name in ARMS:
        base.seed_everything(SEED)
        models[arm_name] = GLIM75Model(table, arm_name)
    counts = {
        name: {
            "total": base.count_parameters(model)[0],
            "backbone": base.count_parameters(model)[1],
        }
        for name, model in models.items()
    }
    no_floor_parameters = dict(models["hgrn_no_floor"].named_parameters())
    monotone_parameters = dict(models["hgrn_monotone"].named_parameters())
    same_schema = {
        key: tuple(parameter.shape)
        for key, parameter in no_floor_parameters.items()
    } == {
        key: tuple(parameter.shape)
        for key, parameter in monotone_parameters.items()
    }
    same_initial_values = same_schema and all(
        torch.equal(no_floor_parameters[key], monotone_parameters[key])
        for key in no_floor_parameters
    )
    hgrn_ratio = counts["hgrn_monotone"]["total"] / counts["rwkv"]["total"]
    contract = {
        "counts": counts,
        "hgrn_pair_total_exact": counts["hgrn_no_floor"]["total"]
        == counts["hgrn_monotone"]["total"],
        "hgrn_pair_backbone_exact": counts["hgrn_no_floor"]["backbone"]
        == counts["hgrn_monotone"]["backbone"],
        "hgrn_pair_parameter_schema_exact": same_schema,
        "hgrn_pair_initial_values_exact": same_initial_values,
        "hgrn_over_rwkv_total_ratio": hgrn_ratio,
        "within_five_percent": abs(hgrn_ratio - 1.0) <= 0.05,
    }
    del models
    gc.collect()
    return contract


def copy_state_to_cpu(model: GLIM75Model) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def run_training_arm(
    arm_name: str,
    condition: str,
    table: torch.Tensor,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    train_starts: np.ndarray,
    regular_starts: list[int],
    heldout_ids: torch.Tensor,
    device: torch.device,
    steps: int,
    global_start: float,
) -> tuple[dict, dict[str, torch.Tensor]]:
    check_deadline(global_start, f"training/{arm_name}/{condition}/start")
    base.seed_everything(SEED)
    started = time.perf_counter()
    model = GLIM75Model(table, arm_name).to(device)
    total_params, body_params = base.count_parameters(model)
    direct = direct_activation_probe(
        model, train_ids, train_starts[0], heldout_ids, device
    )
    direct_pass = direct_activation_pass(arm_name, direct)
    if not direct_pass:
        raise DirectGateFailure(
            f"direct activation failed before training score: {arm_name}/{condition}"
        )
    initial_bpc, initial_tokens = evaluate_bpc_with_deadline(
        model,
        val_ids,
        regular_starts,
        heldout_ids,
        device,
        rare_only=False,
        global_start=global_start,
        stage=f"initial_validation/{arm_name}/{condition}",
    )
    training = base.train_arm(
        model, train_ids, train_starts, heldout_ids, device, steps, global_start
    )
    final_bpc, final_tokens = evaluate_bpc_with_deadline(
        model,
        val_ids,
        regular_starts,
        heldout_ids,
        device,
        rare_only=False,
        global_start=global_start,
        stage=f"final_validation/{arm_name}/{condition}",
    )
    improvement = initial_bpc - final_bpc
    result = {
        "arm": arm_name,
        "condition": condition,
        "seed": SEED,
        "parameters_total": total_params,
        "parameters_backbone": body_params,
        "direct_activation": direct,
        "direct_activation_gate_pass": direct_pass,
        "initial_validation_bpc": initial_bpc,
        "initial_validation_tokens": initial_tokens,
        "final_validation_bpc": final_bpc,
        "validation_tokens": final_tokens,
        "validation_bpc_improvement": improvement,
        "training_improvement_gate_pass": bool(improvement >= 0.05),
        "training": training,
        "arm_elapsed_seconds": time.perf_counter() - started,
    }
    state = copy_state_to_cpu(model)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result, state


def open_scoring_phase(
    arm_results: list[dict],
    trained_states: dict[tuple[str, str], dict[str, torch.Tensor]],
    tables: dict[str, torch.Tensor],
    val_ids: torch.Tensor,
    rare_starts: list[int],
    heldout_ids: torch.Tensor,
    vocab_chars: str,
    device: torch.device,
    global_start: float,
) -> None:
    indexed = {(row["arm"], row["condition"]): row for row in arm_results}
    for arm_name in ARMS:
        for condition in CONDITIONS:
            check_deadline(global_start, f"scoring/{arm_name}/{condition}/start")
            base.seed_everything(SEED)
            model = GLIM75Model(tables[condition], arm_name).to(device)
            model.load_state_dict(trained_states[(arm_name, condition)], strict=True)
            unseen_bpc, unseen_tokens = evaluate_bpc_with_deadline(
                model,
                val_ids,
                rare_starts,
                heldout_ids,
                device,
                rare_only=True,
                global_start=global_start,
                stage=f"unseen/{arm_name}/{condition}",
            )
            row = indexed[(arm_name, condition)]
            row["unseen_context_bpc"] = unseen_bpc
            row["unseen_context_tokens"] = unseen_tokens
            row["output"] = (
                evaluate_output(model, vocab_chars, device, global_start)
                if condition == "true"
                else None
            )
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


def judge(arms: list[dict]) -> dict:
    paired: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in arms:
        paired[row["arm"]][row["condition"]] = row
    missing = [
        f"{arm_name}/{condition}"
        for arm_name in ARMS
        for condition in CONDITIONS
        if condition not in paired[arm_name]
    ]
    if missing:
        return {"decision": "incomplete", "promote_to_five_seeds": False, "missing": missing}
    monotone = paired["hgrn_monotone"]["true"]
    monotone_shuffle = paired["hgrn_monotone"]["shuffle"]
    rwkv = paired["rwkv"]["true"]
    rwkv_shuffle = paired["rwkv"]["shuffle"]
    no_floor = paired["hgrn_no_floor"]["true"]
    monotone_output = monotone["output"]["reserved_row_excluded_greedy"]
    checks = {
        "all_direct_and_learning_gates": all(
            row["direct_activation_gate_pass"]
            and row["training_improvement_gate_pass"]
            for row in arms
        ),
        "validation_better_than_no_floor_by_0.02": monotone[
            "final_validation_bpc"
        ]
        <= no_floor["final_validation_bpc"] - 0.02,
        "validation_better_than_rwkv_by_0.02": monotone["final_validation_bpc"]
        <= rwkv["final_validation_bpc"] - 0.02,
        "unseen_better_than_no_floor_by_0.02": monotone["unseen_context_bpc"]
        <= no_floor["unseen_context_bpc"] - 0.02,
        "unseen_better_than_rwkv_by_0.02": monotone["unseen_context_bpc"]
        <= rwkv["unseen_context_bpc"] - 0.02,
        "shuffle_gap_better_than_rwkv_by_0.02": (
            monotone_shuffle["unseen_context_bpc"] - monotone["unseen_context_bpc"]
        )
        >= (
            rwkv_shuffle["unseen_context_bpc"] - rwkv["unseen_context_bpc"]
        )
        + 0.02,
        "monotone_absolute_shuffle_gap_at_least_0.02": (
            monotone_shuffle["unseen_context_bpc"]
            - monotone["unseen_context_bpc"]
        )
        >= 0.02,
    }
    for comparator_name, comparator in (("no_floor", no_floor), ("rwkv", rwkv)):
        output = comparator["output"]["reserved_row_excluded_greedy"]
        checks[f"repetition_not_worse_than_{comparator_name}"] = monotone_output[
            "mean_trigram_repetition_rate"
        ] <= output["mean_trigram_repetition_rate"]
        checks[f"prompt4gram_not_worse_than_{comparator_name}"] = monotone_output[
            "mean_pairwise_4gram_jaccard"
        ] <= output["mean_pairwise_4gram_jaccard"]
    promoted = all(checks.values())
    return {
        "decision": (
            "promote_frozen_hgrn1_formula_to_five_seeds"
            if promoted
            else "close_hgrn1_monotone_floor_family_no_numeric_repair"
        ),
        "promote_to_five_seeds": promoted,
        "checks": checks,
        "paired_deltas_monotone_minus_controls": {
            "validation_vs_no_floor": monotone["final_validation_bpc"]
            - no_floor["final_validation_bpc"],
            "validation_vs_rwkv": monotone["final_validation_bpc"]
            - rwkv["final_validation_bpc"],
            "unseen_vs_no_floor": monotone["unseen_context_bpc"]
            - no_floor["unseen_context_bpc"],
            "unseen_vs_rwkv": monotone["unseen_context_bpc"]
            - rwkv["unseen_context_bpc"],
            "shuffle_gap_monotone_minus_rwkv": (
                monotone_shuffle["unseen_context_bpc"]
                - monotone["unseen_context_bpc"]
                - rwkv_shuffle["unseen_context_bpc"]
                + rwkv["unseen_context_bpc"]
            ),
        },
    }


def _scan_gradient_fixture(
    parallel: bool,
    *,
    batch: int = 2,
    length: int = 13,
    state_width: int = 5,
    dtype: torch.dtype = torch.float64,
    seed: int = 75075,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    torch.manual_seed(seed)
    shape = (batch, length, state_width)
    candidate_real = torch.randn(*shape, dtype=dtype, requires_grad=True)
    candidate_imag = torch.randn(*shape, dtype=dtype, requires_grad=True)
    raw_decay = torch.randn(*shape, dtype=dtype, requires_grad=True)
    theta = torch.randn(state_width, dtype=dtype, requires_grad=True)
    decay = torch.sigmoid(raw_decay)
    function = complex_affine_scan_parallel if parallel else complex_affine_scan_sequential
    real, imag = function(candidate_real, candidate_imag, decay, theta)
    loss = real.square().mean() + imag.square().mean()
    gradients = torch.autograd.grad(
        loss, (candidate_real, candidate_imag, raw_decay, theta)
    )
    return torch.cat((real, imag), dim=-1).detach(), [item.detach() for item in gradients]


def _full_model_one_step_equivalence() -> dict:
    generator = torch.Generator(device="cpu").manual_seed(75128)
    table = torch.randint(
        0, 2, (257, base.STRUCT_DIM), generator=generator, dtype=torch.int64
    ).float()
    table = table.mul_(2.0).sub_(1.0)
    windows = torch.randint(
        0,
        table.shape[0],
        (2, 17),
        generator=generator,
        dtype=torch.long,
    )
    x = windows[:, :-1]
    y = windows[:, 1:]
    base.seed_everything(SEED)
    parallel_model = GLIM75Model(
        table, "hgrn_monotone", scan_backend="parallel"
    )
    base.seed_everything(SEED)
    sequential_model = GLIM75Model(
        table, "hgrn_monotone", scan_backend="sequential_reference"
    )
    sequential_model.load_state_dict(parallel_model.state_dict(), strict=True)
    parallel_optimizer = torch.optim.AdamW(
        parallel_model.parameters(),
        lr=base.LEARNING_RATE,
        weight_decay=base.WEIGHT_DECAY,
    )
    sequential_optimizer = torch.optim.AdamW(
        sequential_model.parameters(),
        lr=base.LEARNING_RATE,
        weight_decay=base.WEIGHT_DECAY,
    )
    parallel_optimizer.zero_grad(set_to_none=True)
    sequential_optimizer.zero_grad(set_to_none=True)
    parallel_logits = parallel_model(x)
    sequential_logits = sequential_model(x)
    parallel_loss = F.cross_entropy(
        parallel_logits.reshape(-1, parallel_logits.shape[-1]), y.reshape(-1)
    )
    sequential_loss = F.cross_entropy(
        sequential_logits.reshape(-1, sequential_logits.shape[-1]), y.reshape(-1)
    )
    parallel_loss.backward()
    sequential_loss.backward()
    parallel_parameters = dict(parallel_model.named_parameters())
    sequential_parameters = dict(sequential_model.named_parameters())
    gradient_errors = []
    gradients_finite = True
    for name, parallel_parameter in parallel_parameters.items():
        sequential_parameter = sequential_parameters[name]
        if parallel_parameter.grad is None or sequential_parameter.grad is None:
            gradients_finite = gradients_finite and (
                parallel_parameter.grad is None and sequential_parameter.grad is None
            )
            continue
        gradient_errors.append(
            float(
                (parallel_parameter.grad - sequential_parameter.grad).abs().max()
            )
        )
        gradients_finite = bool(
            gradients_finite
            and torch.isfinite(parallel_parameter.grad).all().item()
            and torch.isfinite(sequential_parameter.grad).all().item()
        )
    parallel_optimizer.step()
    sequential_optimizer.step()
    parameter_error = max(
        float(
            (
                parallel_parameters[name].detach()
                - sequential_parameters[name].detach()
            )
            .abs()
            .max()
        )
        for name in parallel_parameters
    )
    return {
        "shape": {"batch": 2, "length": 16, "vocab": 257},
        "maximum_logit_error": float(
            (parallel_logits - sequential_logits).abs().max()
        ),
        "loss_error": float((parallel_loss - sequential_loss).abs()),
        "maximum_gradient_error": max(gradient_errors, default=0.0),
        "maximum_post_step_parameter_error": parameter_error,
        "finite": bool(
            torch.isfinite(parallel_logits).all().item()
            and torch.isfinite(sequential_logits).all().item()
            and torch.isfinite(parallel_loss).item()
            and torch.isfinite(sequential_loss).item()
            and gradients_finite
            and all(
                torch.isfinite(parameter).all().item()
                for parameter in itertools.chain(
                    parallel_parameters.values(), sequential_parameters.values()
                )
            )
        ),
    }


def _synthetic_judge_fixture(output_regression: bool) -> list[dict]:
    arms = []
    for arm_name in ARMS:
        for condition in CONDITIONS:
            final = {"rwkv": 5.10, "hgrn_no_floor": 5.00, "hgrn_monotone": 4.90}[arm_name]
            unseen = {"rwkv": 6.10, "hgrn_no_floor": 6.00, "hgrn_monotone": 5.90}[arm_name]
            if condition == "shuffle":
                unseen += {"rwkv": 0.05, "hgrn_no_floor": 0.06, "hgrn_monotone": 0.10}[arm_name]
            repetition = 0.20 if arm_name != "hgrn_monotone" else 0.10
            overlap = 0.20 if arm_name != "hgrn_monotone" else 0.10
            if output_regression and arm_name == "hgrn_monotone":
                repetition = 0.30
            arms.append(
                {
                    "arm": arm_name,
                    "condition": condition,
                    "direct_activation_gate_pass": True,
                    "training_improvement_gate_pass": True,
                    "final_validation_bpc": final,
                    "unseen_context_bpc": unseen,
                    "output": (
                        {
                            "reserved_row_excluded_greedy": {
                                "mean_trigram_repetition_rate": repetition,
                                "mean_pairwise_4gram_jaccard": overlap,
                            }
                        }
                        if condition == "true"
                        else None
                    ),
                }
            )
    return arms


def self_test() -> dict:
    card_sha = verify_frozen_card()
    parallel_output, parallel_gradients = _scan_gradient_fixture(parallel=True)
    sequential_output, sequential_gradients = _scan_gradient_fixture(parallel=False)
    exact_forward_error = float((parallel_output - sequential_output).abs().max())
    exact_gradient_error = max(
        float((left - right).abs().max())
        for left, right in zip(parallel_gradients, sequential_gradients)
    )
    actual_parallel_output, actual_parallel_gradients = _scan_gradient_fixture(
        parallel=True,
        batch=base.BATCH_SIZE,
        length=base.SEQ_LEN,
        state_width=HGRN_STATE,
        dtype=torch.float32,
        seed=75129,
    )
    actual_sequential_output, actual_sequential_gradients = _scan_gradient_fixture(
        parallel=False,
        batch=base.BATCH_SIZE,
        length=base.SEQ_LEN,
        state_width=HGRN_STATE,
        dtype=torch.float32,
        seed=75129,
    )
    actual_forward_error = float(
        (actual_parallel_output - actual_sequential_output).abs().max()
    )
    actual_gradient_error = max(
        float((left - right).abs().max())
        for left, right in zip(
            actual_parallel_gradients, actual_sequential_gradients
        )
    )
    one_step_equivalence = _full_model_one_step_equivalence()
    gamma_logits = torch.tensor(
        [[0.0, 1.0, -1.0], [1.0, -1.0, 0.0]], dtype=torch.float64
    )
    floors = exclusive_layer_floors(gamma_logits)
    floor_exact = bool(
        torch.equal(floors[0], torch.zeros_like(floors[0]))
        and torch.all(floors[1:] >= floors[:-1]).item()
        and torch.all(floors < 1).item()
    )
    table = torch.zeros(2_561, base.STRUCT_DIM)
    parameters = parameter_contract(table)
    branch_gradients = {}
    for monotone_floor in (False, True):
        base.seed_everything(SEED)
        backbone = HGRN1Backbone(monotone_floor=monotone_floor)
        backbone.collect_diagnostics = True
        branch_input = torch.randn(2, 9, base.HIDDEN)
        branch_output = backbone(branch_input)
        backbone.collect_diagnostics = False
        branch_output.square().mean().backward()
        gamma_grad = gradient_norm((backbone.gamma_logits,))
        forget_grad = gradient_norm(
            parameter
            for block in backbone.blocks
            for parameter in block.time_mix.forget_proj.parameters()
        )
        branch_gradients[str(monotone_floor)] = {
            "gamma_grad_norm": gamma_grad,
            "forget_grad_norm": forget_grad,
            "body_grad_norm": gradient_norm(backbone.parameters()),
            "minimum_state_change": min(
                float(
                    block.time_mix.last_diagnostics[
                        "state_temporal_change_mean_abs"
                    ]
                )
                for block in backbone.blocks
            ),
            "minimum_output_change": min(
                float(
                    block.time_mix.last_diagnostics[
                        "output_temporal_change_mean_abs"
                    ]
                )
                for block in backbone.blocks
            ),
        }
    pass_fixture = judge(_synthetic_judge_fixture(output_regression=False))
    fail_fixture = judge(_synthetic_judge_fixture(output_regression=True))
    logits = torch.tensor([9.0, 8.0, 7.0])
    checks = {
        "card_sha_frozen": card_sha == EXPECTED_CARD_SHA256,
        "small_float64_scan_forward_1e_10": exact_forward_error <= 1e-10,
        "small_float64_scan_gradient_1e_9": exact_gradient_error <= 1e-9,
        "actual_float32_scan_forward_registered_tolerance": actual_forward_error
        <= SCAN_F32_FORWARD_ATOL,
        "actual_float32_scan_gradient_registered_tolerance": actual_gradient_error
        <= SCAN_F32_GRADIENT_ATOL,
        "full_model_logits_registered_tolerance": one_step_equivalence[
            "maximum_logit_error"
        ]
        <= MODEL_F32_LOGIT_ATOL,
        "full_model_loss_registered_tolerance": one_step_equivalence["loss_error"]
        <= MODEL_F32_LOSS_ATOL,
        "full_model_gradients_registered_tolerance": one_step_equivalence[
            "maximum_gradient_error"
        ]
        <= MODEL_F32_GRADIENT_ATOL,
        "full_model_adamw_step_registered_tolerance": one_step_equivalence[
            "maximum_post_step_parameter_error"
        ]
        <= MODEL_F32_STEP_ATOL,
        "full_model_equivalence_all_finite": one_step_equivalence["finite"],
        "exclusive_floor_exact_and_monotone": floor_exact,
        "hgrn_pair_total_parameters_exact": parameters["hgrn_pair_total_exact"],
        "hgrn_pair_backbone_parameters_exact": parameters[
            "hgrn_pair_backbone_exact"
        ],
        "hgrn_pair_schema_exact": parameters["hgrn_pair_parameter_schema_exact"],
        "hgrn_pair_initial_values_exact": parameters[
            "hgrn_pair_initial_values_exact"
        ],
        "hgrn_rwkv_total_within_five_percent": parameters["within_five_percent"],
        "no_floor_gamma_is_disconnected_control": branch_gradients["False"][
            "gamma_grad_norm"
        ]
        == 0.0,
        "monotone_gamma_forget_body_gradients_nonzero": branch_gradients["True"][
            "gamma_grad_norm"
        ]
        > 1e-6
        and branch_gradients["True"]["forget_grad_norm"] > 1e-6
        and branch_gradients["True"]["body_grad_norm"] > 1e-6,
        "both_hgrn_branches_change_state_and_output": all(
            row["minimum_state_change"] > 1e-6
            and row["minimum_output_change"] > 1e-6
            for row in branch_gradients.values()
        ),
        "registered_expected_parameter_counts": parameters["counts"]["rwkv"][
            "total"
        ]
        == 477_953
        and parameters["counts"]["hgrn_monotone"]["total"] == 478_395,
        "masked_decoder_changes_only_reserved_choice": choose_next_id(logits, False)
        == 0
        and choose_next_id(logits, True) == 1,
        "judge_accepts_complete_pass_fixture": pass_fixture["promote_to_five_seeds"],
        "judge_rejects_output_regression": not fail_fixture["promote_to_five_seeds"],
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "small_float64_scan": {
            "maximum_forward_error": exact_forward_error,
            "maximum_gradient_error": exact_gradient_error,
        },
        "actual_float32_scan": {
            "shape": {
                "batch": base.BATCH_SIZE,
                "length": base.SEQ_LEN,
                "state_width": HGRN_STATE,
            },
            "maximum_forward_error": actual_forward_error,
            "maximum_gradient_error": actual_gradient_error,
            "forward_atol": SCAN_F32_FORWARD_ATOL,
            "gradient_atol": SCAN_F32_GRADIENT_ATOL,
        },
        "full_model_one_step_equivalence": one_step_equivalence,
        "parameter_contract": parameters,
        "branch_gradient_contract": branch_gradients,
        "card_sha256": card_sha,
    }


def main() -> None:
    if hasattr(__import__("sys").stdout, "reconfigure"):
        __import__("sys").stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("self-test", "preflight", "run"), default="self-test"
    )
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt")
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    card_sha = verify_frozen_card()
    if args.mode == "self-test":
        report = self_test()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["status"] != "pass":
            raise SystemExit(3)
        return

    global_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GLIM75 preflight/run requires CUDA")
    torch.set_float32_matmul_precision("high")
    steps = 1 if args.mode == "preflight" else base.TRAIN_STEPS
    output_path = args.output or Path(
        "GLIM_75_HGRN1_PREFLIGHT.json"
        if args.mode == "preflight"
        else "GLIM_75_HGRN1_RESULTS.json"
    )

    table, vocab_chars, checkpoint_metadata = base.load_glim_contract(args.checkpoint)
    text = base.extract_korean_text(args.data, base.DATA_CHARS)
    ids = base.encode_text(text, vocab_chars)
    train_ids = ids[: base.TRAIN_CHARS]
    val_ids = ids[base.TRAIN_CHARS :]
    heldout = base.choose_holdouts(train_ids, val_ids, vocab_chars)
    heldout_tensor = torch.tensor(heldout, dtype=torch.long)
    regular_starts, rare_starts = base.build_eval_starts(val_ids, heldout_tensor)
    if args.mode == "preflight":
        regular_starts = regular_starts[:2]
        rare_starts = rare_starts[:2]
    shuffled_table, permutation, changed_rate = base.make_frequency_matched_shuffle(
        table, train_ids, vocab_chars, SEED + 7
    )
    rng = np.random.default_rng(SEED + 11)
    train_starts = rng.integers(
        0,
        len(train_ids) - base.SEQ_LEN - 1,
        size=(steps, base.BATCH_SIZE),
        dtype=np.int64,
    )
    parameters = parameter_contract(table)
    parameter_gate = bool(
        parameters["hgrn_pair_total_exact"]
        and parameters["hgrn_pair_backbone_exact"]
        and parameters["hgrn_pair_parameter_schema_exact"]
        and parameters["hgrn_pair_initial_values_exact"]
        and parameters["within_five_percent"]
    )
    if not parameter_gate:
        raise RuntimeError(f"parameter contract failed before training: {parameters}")

    results = {
        "experiment": EXPERIMENT,
        "status": "running",
        "mode": args.mode,
        "started_unix": time.time(),
        "preregistered_card": str(CARD_PATH.resolve()),
        "preregistered_card_sha256": card_sha,
        "contract": {
            "data_path": str(args.data.resolve()),
            "data_sha256": base.sha256_file(args.data),
            "checkpoint_path": str(args.checkpoint.resolve()),
            "checkpoint_sha256": base.sha256_file(args.checkpoint),
            "checkpoint_experiment": checkpoint_metadata.get("experiment_name"),
            "source_characters": base.DATA_CHARS,
            "train_characters": len(train_ids),
            "validation_characters": len(val_ids),
            "frame_width": int(table.shape[1]),
            "vocab_size": len(vocab_chars) + 1,
            "sequence_length": base.SEQ_LEN,
            "batch_size": base.BATCH_SIZE,
            "steps_per_arm": steps,
            "registered_steps_per_arm": base.TRAIN_STEPS,
            "learning_rate": base.LEARNING_RATE,
            "seed": SEED,
            "hgrn_complex_state_width": HGRN_STATE,
            "holdout_ids": heldout,
            "rare_raw_sites": int(
                (
                    torch.isin(val_ids[:-1], heldout_tensor)
                    & ~torch.isin(val_ids[1:], heldout_tensor)
                ).sum()
            ),
            "shuffle_changed_used_row_rate": changed_rate,
            "shuffle_permutation_sha256": sha256_bytes(
                permutation.numpy().tobytes()
            ),
            "train_starts_sha256": sha256_bytes(train_starts.tobytes()),
            "parameter_contract": parameters,
            "arms": list(ARMS),
            "conditions": list(CONDITIONS),
            "prompts": list(PROMPTS),
            "output_characters_per_prompt": OUTPUT_CHARACTERS,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(device),
            "fla_version": getattr(__import__("fla"), "__version__", "unknown"),
        },
        "arms": [],
        "errors": [],
        "performance_score_opened": False,
        "scorer_dry_run_completed": False,
    }
    print(
        json.dumps(
            {"contract": results["contract"], "environment": results["environment"]},
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )

    trained_states: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    tables = {"true": table, "shuffle": shuffled_table}
    current_phase = "direct_training"
    current_arm = None
    current_condition = None
    try:
        for arm_name in ARMS:
            for condition in CONDITIONS:
                current_arm = arm_name
                current_condition = condition
                print(f"[DIRECT] {arm_name}/{condition} steps={steps}", flush=True)
                row, state = run_training_arm(
                    arm_name,
                    condition,
                    tables[condition],
                    train_ids,
                    val_ids,
                    train_starts,
                    regular_starts,
                    heldout_tensor,
                    device,
                    steps,
                    global_start,
                )
                results["arms"].append(row)
                trained_states[(arm_name, condition)] = state
                if args.mode == "run" and not row["training_improvement_gate_pass"]:
                    raise DirectGateFailure(
                        "60-step training improvement direct gate failed; score remains sealed: "
                        f"{arm_name}/{condition} improvement={row['validation_bpc_improvement']}"
                    )
        if args.mode == "run":
            current_phase = "scoring"
            current_arm = None
            current_condition = None
            results["performance_score_opened"] = True
            open_scoring_phase(
                results["arms"],
                trained_states,
                tables,
                val_ids,
                rare_starts,
                heldout_tensor,
                vocab_chars,
                device,
                global_start,
            )
            results["judgment"] = judge(results["arms"])
        else:
            current_phase = "preflight_scorer_dry_run"
            current_arm = None
            current_condition = None
            open_scoring_phase(
                results["arms"],
                trained_states,
                tables,
                val_ids,
                rare_starts,
                heldout_tensor,
                vocab_chars,
                device,
                global_start,
            )
            diagnostic_judge = judge(results["arms"])
            results["scorer_dry_run_completed"] = True
            results["preflight_diagnostic_only"] = {
                "performance_interpretation_forbidden": True,
                "judge_structure": diagnostic_judge,
            }
            results["preflight_checks"] = {
                "all_six_actual_type_arms_completed": len(results["arms"]) == 6,
                "all_direct_activation_gates": all(
                    row["direct_activation_gate_pass"] for row in results["arms"]
                ),
                "parameter_contract": parameter_gate,
                "shuffle_changed_over_90pct": changed_rate >= 0.90,
                "rare_gate_feasible_in_registered_run": results["contract"][
                    "rare_raw_sites"
                ]
                >= 32,
                "rare_only_actual_evaluator_completed": all(
                    int(row.get("unseen_context_tokens", 0)) > 0
                    for row in results["arms"]
                ),
                "all_three_true_outputs_completed": all(
                    row.get("output") is not None
                    for row in results["arms"]
                    if row["condition"] == "true"
                ),
                "masked_outputs_have_no_reserved_ids": all(
                    token_id != 0
                    for row in results["arms"]
                    if row["condition"] == "true"
                    for item in row["output"]["reserved_row_excluded_greedy"][
                        "prompts"
                    ]
                    for token_id in item["generated_ids"]
                ),
                "actual_judge_contract_completed": set(
                    diagnostic_judge.get("checks", {})
                )
                == EXPECTED_JUDGE_CHECKS,
                "performance_score_remained_sealed": not results[
                    "performance_score_opened"
                ],
                "scorer_dry_run_completed": results["scorer_dry_run_completed"],
            }
    except Exception as exc:
        if isinstance(exc, DirectGateFailure):
            classification = "valid_direct_gate_fail_close_family"
        elif isinstance(exc, TimeoutError):
            classification = "budget_limited_no_verdict"
        else:
            classification = "invalid_no_verdict"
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

    expected = len(ARMS) * len(CONDITIONS)
    if results["errors"]:
        classification = results["errors"][0]["classification"]
        if classification == "valid_direct_gate_fail_close_family":
            results["status"] = "direct_activation_fail_no_score_close_family"
            decision = "DIRECT_ACTIVATION_FAIL_NO_SCORE_CLOSE_FAMILY"
        elif classification == "budget_limited_no_verdict":
            results["status"] = "budget_limited_no_verdict"
            decision = "BUDGET_LIMITED_NO_VERDICT"
        else:
            results["status"] = "invalid_no_verdict"
            decision = "INVALID_NO_VERDICT"
        results["judgment"] = {
            "decision": decision,
            "promote_to_five_seeds": False,
            "family_closed": classification == "valid_direct_gate_fail_close_family",
        }
    elif len(results["arms"]) == expected:
        results["status"] = "complete"
    else:
        results["status"] = "incomplete"
    elapsed = time.perf_counter() - global_start
    results["elapsed_seconds"] = elapsed
    training_characters = sum(row["training"]["characters"] for row in results["arms"])
    evaluation_characters = sum(
        row["initial_validation_tokens"] + row["validation_tokens"]
        for row in results["arms"]
    ) + sum(int(row.get("unseen_context_tokens", 0)) for row in results["arms"])
    generation_characters = sum(
        len(item["generated_ids"])
        for row in results["arms"]
        if row.get("output") is not None
        for decoder in ("raw_greedy", "reserved_row_excluded_greedy")
        for item in row["output"][decoder]["prompts"]
    )
    results["cost_ledger"] = {
        "wall_clock_seconds": elapsed,
        "training_characters": training_characters,
        "evaluation_characters": evaluation_characters,
        "generation_characters": generation_characters,
        "training_characters_per_wall_second": training_characters / max(elapsed, 1e-9),
        "hardware": results["environment"]["device"],
        "stop_reason": (
            "completed registered scope"
            if results["status"] == "complete"
            else results["status"]
        ),
        "agents_total": 2,
        "subagents": 1,
        "tool_calls_inside_experiment": 0,
        "llm_token_counts": "not exposed to local experiment process",
        "classification": "필수 탐색 + 직접발동 1씨앗",
    }
    output_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[WROTE] {output_path.resolve()}", flush=True)
    print(
        json.dumps(
            results.get("judgment", results.get("preflight_checks")),
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if results["status"] != "complete":
        raise SystemExit(2)
    if args.mode == "preflight" and not all(results["preflight_checks"].values()):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
