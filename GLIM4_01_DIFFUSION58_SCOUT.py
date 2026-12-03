#!/usr/bin/env python3
"""GLIM4 01 - conditional diffusion over the native 58-bit GLIM frame.

This is a deliberately small, audit-first scout.  It does not claim a
tractable language-model BPC for diffusion.  It asks three narrower questions:

1. Does iterative denoising beat a parameter-matched one-shot 58-bit head?
2. Does the real GLIM code ownership beat a frequency-matched ownership shuffle?
3. Is any failure specific to the extremely sparse 58-bit code space, or does a
   paper-faithful minimal 12-bit token-ID diffusion control fail as well?

The backbone is the 2-layer/H96 direct plate used by GLIM79, with the repaired
``s = log2(half-life)`` decay parameterization.  Block size is one: GLIM4_01
tests the output algorithm only.  Multi-token block diffusion is reserved for a
later experiment if this scout passes.

Training modes are guarded by ``glim_pipeline_status.json`` so this file cannot
silently start a second CUDA training job while GLIM104 or the automatic decay
pipeline owns the GPU.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_61P_BACKBONE_TOURNAMENT as direct


EXPERIMENT = "GLIM4_01_DIFFUSION58_SCOUT"
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name("GLIM4_01_DIFFUSION58_CARD.md")
DEFAULT_DATA = SCRIPT_PATH.with_name("glim_j_train.jsonl")
DEFAULT_CHECKPOINT = SCRIPT_PATH.with_name("glim_50_finite_role_replay_2g_ep1.pt")
DEFAULT_OUTPUT = SCRIPT_PATH.with_name("glim4_01_diffusion58_scout_results.json")
PIPELINE_STATUS = SCRIPT_PATH.with_name("glim_pipeline_status.json")

FRAME_BITS = 58
VOCAB_SIZE = 2_561
ID_BITS = math.ceil(math.log2(VOCAB_SIZE))
HIDDEN = 96
LAYERS = 2
SEQ_LEN = 128
BATCH_SIZE = 8
TRAIN_END = 450_000
DISCOVERY_END = 500_000
REGISTERED_STEPS = 60
EVAL_WINDOWS = 16
LEARNING_RATE = 2.0e-3
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
SEED = 401_001
SHUFFLE_SEED = 401_058
TAU_MAX = float(SEQ_LEN)
DECAY_W_MAX = -0.001
SCAN_CHUNK = 16

DENOISER_WIDTH = 102
DENOISER_BLOCKS = 2
TIME_EMBED_DIM = 32
EVAL_DENOISE_STEPS = (1, 4, 8, 15)
EVAL_NOISE_SEEDS = (401_101, 401_102, 401_103)

ARMS = (
    "SOFTMAX",
    "ONESHOT58",
    "DIFFUSION12_ID",
    "DIFFUSION58_GLIM",
    "DIFFUSION58_SHUFFLED",
)
DIFFUSION_ARMS = ARMS[1:]

EXPECTED_DATA_SHA256 = (
    "b24d2f1fcab24536774606f0f6b198aec647561e72f36cfbfdf7968d5b245737"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3"
)


class ContractError(RuntimeError):
    """The experiment no longer matches its registered causal contract."""


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def module_sha256(module: nn.Module) -> str:
    return tensor_map_sha256(module.state_dict().items())


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def finite_tree(value: Any) -> bool:
    if isinstance(value, dict):
        return all(finite_tree(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_tree(item) for item in value)
    if isinstance(value, (float, np.floating)):
        return math.isfinite(float(value))
    return True


def assert_cuda_not_owned() -> dict[str, Any]:
    if not PIPELINE_STATUS.exists():
        return {"status_file": False, "owner": None, "pass": True}
    status = json.loads(PIPELINE_STATUS.read_text(encoding="utf-8"))
    owner = status.get("gpu")
    allowed = owner in (None, "", EXPERIMENT, "GLIM4_01")
    receipt = {
        "status_file": True,
        "owner": owner,
        "phase": status.get("phase"),
        "updated": status.get("updated"),
        "pass": allowed,
    }
    if not allowed:
        raise ContractError(
            f"CUDA is owned by {owner!r} ({status.get('phase')}); "
            "GLIM4_01 refuses concurrent training"
        )
    return receipt


class LogTauTimeMixing(nn.Module):
    """GLIM79 time mixing with the GLIM61 winning log-half-life parameter."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.mu_r = nn.Parameter(torch.full((dim,), 0.5))
        self.mu_k = nn.Parameter(torch.full((dim,), 0.5))
        self.mu_v = nn.Parameter(torch.full((dim,), 0.5))
        self.w_r = nn.Linear(dim, dim, bias=False)
        self.w_k = nn.Linear(dim, dim, bias=False)
        self.w_v = nn.Linear(dim, dim, bias=False)
        self.w_o = nn.Linear(dim, dim, bias=False)
        self.s = nn.Parameter(torch.linspace(0.0, math.log2(TAU_MAX), dim))

    def effective_w(self) -> torch.Tensor:
        raw = -math.log(2.0) / torch.pow(2.0, self.s)
        return torch.clamp(raw, max=DECAY_W_MAX)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        previous = torch.zeros_like(x)
        previous[:, 1:] = x[:, :-1]
        mix_r = torch.sigmoid(self.mu_r)
        mix_k = torch.sigmoid(self.mu_k)
        mix_v = torch.sigmoid(self.mu_v)
        receptance = torch.sigmoid(
            self.w_r(mix_r * x + (1.0 - mix_r) * previous)
        )
        key = self.w_k(mix_k * x + (1.0 - mix_k) * previous)
        value = self.w_v(mix_v * x + (1.0 - mix_v) * previous)
        effective_w = self.effective_w()
        decay = torch.exp(effective_w)
        weight = torch.exp(
            torch.clamp(effective_w.view(1, 1, dim) + key, max=30.0)
        )
        weighted_value = weight * value
        numerator = torch.zeros(batch, dim, device=x.device, dtype=x.dtype)
        denominator = torch.zeros_like(numerator)
        output = torch.empty_like(x)
        for start in range(0, length, SCAN_CHUNK):
            end = min(start + SCAN_CHUNK, length)
            numerator_before, numerator = direct.RWKVTimeMixing._parallel_decay_scan(
                numerator, weighted_value[:, start:end], decay
            )
            denominator_before, denominator = direct.RWKVTimeMixing._parallel_decay_scan(
                denominator, weight[:, start:end], decay
            )
            output[:, start:end] = (
                numerator_before + weighted_value[:, start:end]
            ) / (denominator_before + weight[:, start:end] + 1.0e-8)
        return self.w_o(receptance * output)


class LogTauRWKVBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(HIDDEN)
        self.norm2 = nn.LayerNorm(HIDDEN)
        self.time_mix = LogTauTimeMixing(HIDDEN)
        self.channel_mix = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN * 4),
            nn.GELU(),
            nn.Linear(HIDDEN * 4, HIDDEN),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.time_mix(self.norm1(x))
        return x + self.channel_mix(self.norm2(x))


class SharedBody(nn.Module):
    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.projection = direct.GLIMProjection(table.float())
        self.blocks = nn.ModuleList([LogTauRWKVBlock() for _ in range(LAYERS)])

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.projection(token_ids)
        for block in self.blocks:
            hidden = block(hidden)
        return hidden


class SoftmaxModel(nn.Module):
    def __init__(self, body: SharedBody) -> None:
        super().__init__()
        self.body = body
        self.head = nn.Linear(HIDDEN, VOCAB_SIZE)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(token_ids))


def timestep_embedding(timestep: torch.Tensor, dim: int) -> torch.Tensor:
    if dim % 2:
        raise ValueError("time embedding dimension must be even")
    half = dim // 2
    frequencies = torch.exp(
        torch.linspace(0.0, math.log(1000.0), half, device=timestep.device)
    )
    angles = 2.0 * math.pi * timestep.float().unsqueeze(1) * frequencies.unsqueeze(0)
    return torch.cat((torch.sin(angles), torch.cos(angles)), dim=1)


class AdaLNBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.modulation = nn.Linear(width, width * 2)
        self.ff = nn.Sequential(
            nn.Linear(width, width * 4),
            nn.GELU(),
            nn.Linear(width * 4, width),
        )

    def forward(self, hidden: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        scale, shift = self.modulation(condition).chunk(2, dim=-1)
        modulated = self.norm(hidden) * (1.0 + scale) + shift
        return hidden + self.ff(modulated)


class ConditionalDiffusionHead(nn.Module):
    """Joint inter-bit denoiser for one future token (block size m=1)."""

    def __init__(self, code_bits: int) -> None:
        super().__init__()
        self.code_bits = int(code_bits)
        self.noisy_projection = nn.Linear(self.code_bits, DENOISER_WIDTH)
        self.context_projection = nn.Linear(HIDDEN, DENOISER_WIDTH)
        self.time_mlp = nn.Sequential(
            nn.Linear(TIME_EMBED_DIM, DENOISER_WIDTH),
            nn.SiLU(),
            nn.Linear(DENOISER_WIDTH, DENOISER_WIDTH),
        )
        self.blocks = nn.ModuleList(
            [AdaLNBlock(DENOISER_WIDTH) for _ in range(DENOISER_BLOCKS)]
        )
        self.final_norm = nn.LayerNorm(DENOISER_WIDTH)
        self.output = nn.Linear(DENOISER_WIDTH, self.code_bits)

    def forward(
        self, noisy_code: torch.Tensor, timestep: torch.Tensor, context: torch.Tensor
    ) -> torch.Tensor:
        condition = self.context_projection(context)
        condition = condition + self.time_mlp(
            timestep_embedding(timestep, TIME_EMBED_DIM)
        )
        hidden = self.noisy_projection(noisy_code)
        for block in self.blocks:
            hidden = block(hidden, condition)
        return self.output(self.final_norm(hidden))


class DiffusionModel(nn.Module):
    def __init__(self, body: SharedBody, code_bits: int) -> None:
        super().__init__()
        self.body = body
        self.head = ConditionalDiffusionHead(code_bits)


def build_model(arm: str, table: torch.Tensor) -> nn.Module:
    if arm not in ARMS:
        raise ValueError(arm)
    seed_everything(SEED)
    body = SharedBody(table)
    torch.manual_seed(SEED + 1)
    if arm == "SOFTMAX":
        return SoftmaxModel(body)
    bits = ID_BITS if arm == "DIFFUSION12_ID" else FRAME_BITS
    return DiffusionModel(body, bits)


def id_codebook(size: int = VOCAB_SIZE) -> torch.Tensor:
    values = torch.arange(size, dtype=torch.long).unsqueeze(1)
    shifts = torch.arange(ID_BITS - 1, -1, -1, dtype=torch.long).unsqueeze(0)
    return ((values >> shifts) & 1).float()


def frequency_matched_ownership_shuffle(
    table: torch.Tensor, train_ids: torch.Tensor, vocab_chars: str
) -> tuple[torch.Tensor, dict[str, Any]]:
    counts = torch.bincount(train_ids, minlength=VOCAB_SIZE).cpu().numpy()
    groups: dict[tuple[bool, int], list[int]] = defaultdict(list)
    for token_id in range(1, VOCAB_SIZE):
        character = vocab_chars[token_id - 1]
        is_hangul = "가" <= character <= "힣"
        frequency_band = int(math.log2(int(counts[token_id]) + 1))
        groups[(is_hangul, frequency_band)].append(token_id)

    permutation = np.arange(VOCAB_SIZE, dtype=np.int64)
    rng = np.random.default_rng(SHUFFLE_SEED)
    for members in groups.values():
        if len(members) < 2:
            continue
        shift = int(rng.integers(1, len(members)))
        permutation[np.asarray(members)] = np.roll(np.asarray(members), shift)

    permutation_tensor = torch.from_numpy(permutation)
    used = torch.unique(train_ids)
    used = used[used.ne(0)]
    changed_rate = float(
        permutation_tensor[used].ne(used).float().mean().item()
    )
    shuffled = table[permutation_tensor].contiguous()
    if not torch.equal(
        torch.sort(torch.unique(table, dim=0), dim=0).values,
        torch.sort(torch.unique(shuffled, dim=0), dim=0).values,
    ):
        # The equality above is intentionally redundant with the permutation
        # contract; it catches accidental row mutation during future edits.
        raise ContractError("ownership shuffle changed the code row set")
    if changed_rate < 0.90:
        raise ContractError(f"shuffle changed only {changed_rate:.3%} of used IDs")
    return shuffled, {
        "seed": SHUFFLE_SEED,
        "used_id_changed_rate": changed_rate,
        "fixed_reserved_id0": int(permutation[0]) == 0,
        "permutation_sha256": hashlib.sha256(permutation.tobytes()).hexdigest(),
    }


def codebook_contract(table: torch.Tensor) -> dict[str, Any]:
    values = sorted(float(value) for value in torch.unique(table).tolist())
    unique_rows = int(torch.unique(table, dim=0).shape[0])
    return {
        "shape": list(table.shape),
        "values": values,
        "unique_rows": unique_rows,
        "constant_bits": int(table.amin(0).eq(table.amax(0)).sum().item()),
        "pass": tuple(table.shape) == (VOCAB_SIZE, FRAME_BITS)
        and values == [0.0, 1.0]
        and unique_rows == VOCAB_SIZE,
    }


def load_inputs(
    data_path: Path, checkpoint_path: Path
) -> tuple[torch.Tensor, str, torch.Tensor, torch.Tensor, dict[str, Any]]:
    table, vocab_chars, checkpoint_metadata = direct.load_glim_contract(
        checkpoint_path
    )
    contract = codebook_contract(table)
    if not contract["pass"]:
        raise ContractError(f"GLIM frame contract failed: {contract}")
    text = direct.extract_korean_text(data_path, DISCOVERY_END)
    ids = direct.encode_text(text, vocab_chars)
    if ids.shape != (DISCOVERY_END,) or ids.dtype != torch.long:
        raise ContractError(f"encoded data drifted: {ids.shape}/{ids.dtype}")
    return (
        table.float().contiguous(),
        vocab_chars,
        ids[:TRAIN_END].contiguous(),
        ids[TRAIN_END:].contiguous(),
        {"frame": contract, "checkpoint": checkpoint_metadata},
    )


def registered_train_starts(steps: int) -> np.ndarray:
    rng = np.random.default_rng(SEED + 2)
    starts = rng.integers(
        0, TRAIN_END - SEQ_LEN - 1, size=(steps, BATCH_SIZE), dtype=np.int64
    )
    return starts


def registered_eval_starts() -> np.ndarray:
    return np.linspace(
        0,
        DISCOVERY_END - TRAIN_END - SEQ_LEN - 1,
        EVAL_WINDOWS,
        dtype=np.int64,
    )


def make_batch(
    ids: torch.Tensor, starts: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [int(start) for start in starts]
    x = torch.stack([ids[start : start + SEQ_LEN] for start in rows])
    y = torch.stack([ids[start + 1 : start + SEQ_LEN + 1] for start in rows])
    return x.to(device), y.to(device)


def diffusion_training_loss(
    model: DiffusionModel,
    token_ids: torch.Tensor,
    targets: torch.Tensor,
    codebook: torch.Tensor,
    one_shot: bool,
) -> torch.Tensor:
    context = model.body(token_ids).reshape(-1, HIDDEN)
    clean = codebook[targets].reshape(-1, codebook.shape[1]).mul(2.0).sub(1.0)
    noise = torch.randn_like(clean)
    if one_shot:
        timestep = torch.ones(clean.shape[0], device=clean.device)
    else:
        timestep = torch.rand(clean.shape[0], device=clean.device)
    noisy = (1.0 - timestep.unsqueeze(1)) * clean
    noisy = noisy + timestep.unsqueeze(1) * noise
    predicted_clean = model.head(noisy, timestep, context)
    return F.mse_loss(predicted_clean, clean)


@torch.no_grad()
def sample_clean_code(
    head: ConditionalDiffusionHead,
    context: torch.Tensor,
    steps: int,
    generator: torch.Generator | None = None,
    initial_noise: torch.Tensor | None = None,
) -> torch.Tensor:
    if steps < 1:
        raise ValueError("denoising steps must be positive")
    if initial_noise is None:
        state = torch.randn(
            context.shape[0],
            head.code_bits,
            device=context.device,
            dtype=context.dtype,
            generator=generator,
        )
    else:
        state = initial_noise.clone()
    schedule = torch.linspace(1.0, 0.0, steps + 1, device=context.device)
    for index in range(steps):
        current_t = schedule[index]
        previous_t = schedule[index + 1]
        timestep = current_t.expand(context.shape[0])
        predicted_clean = head(state, timestep, context)
        ratio = previous_t / current_t
        state = ratio * state + (1.0 - ratio) * predicted_clean
    return state


@torch.no_grad()
def hard_code_metrics(
    analog: torch.Tensor, target_ids: torch.Tensor, codebook: torch.Tensor
) -> dict[str, float | int]:
    hard = analog.ge(0.0)
    target = codebook[target_ids].bool()
    bit_correct = int(hard.eq(target).sum().item())
    exact_target = int(hard.eq(target).all(dim=1).sum().item())
    bipolar_hard = hard.float().mul(2.0).sub(1.0)
    bipolar_codebook = codebook.float().mul(2.0).sub(1.0)
    similarity = bipolar_hard @ bipolar_codebook.T
    best_similarity, nearest_ids = similarity.max(dim=1)
    nearest_hamming = (codebook.shape[1] - best_similarity) * 0.5
    valid = nearest_hamming.eq(0.0)
    return {
        "tokens": int(target_ids.numel()),
        "bits": int(target_ids.numel() * codebook.shape[1]),
        "bit_correct": bit_correct,
        "exact_target": exact_target,
        "valid_frames": int(valid.sum().item()),
        "nearest_correct": int(nearest_ids.eq(target_ids).sum().item()),
        "nearest_hamming_sum": float(nearest_hamming.sum().item()),
    }


def merge_hard_metrics(rows: list[dict[str, float | int]], seconds: float) -> dict[str, float | int]:
    totals = {
        key: sum(float(row[key]) for row in rows)
        for key in (
            "tokens",
            "bits",
            "bit_correct",
            "exact_target",
            "valid_frames",
            "nearest_correct",
            "nearest_hamming_sum",
        )
    }
    tokens = max(1.0, totals["tokens"])
    bits = max(1.0, totals["bits"])
    return {
        "tokens": int(totals["tokens"]),
        "bit_accuracy": totals["bit_correct"] / bits,
        "exact_target_rate": totals["exact_target"] / tokens,
        "strict_valid_rate": totals["valid_frames"] / tokens,
        "invalid_rate": 1.0 - totals["valid_frames"] / tokens,
        "nearest_token_accuracy": totals["nearest_correct"] / tokens,
        "mean_nearest_hamming": totals["nearest_hamming_sum"] / tokens,
        "sampling_seconds": seconds,
        "frames_per_second": totals["tokens"] / max(seconds, 1.0e-9),
    }


@torch.no_grad()
def evaluate_softmax(
    model: SoftmaxModel,
    discovery_ids: torch.Tensor,
    starts: np.ndarray,
    device: torch.device,
) -> dict[str, float | int]:
    model.eval()
    total_nll = 0.0
    total_correct = 0
    total_tokens = 0
    started = time.perf_counter()
    for offset in range(0, len(starts), BATCH_SIZE):
        x, y = make_batch(discovery_ids, starts[offset : offset + BATCH_SIZE], device)
        logits = model(x)
        total_nll += float(
            F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE), y.reshape(-1), reduction="sum"
            ).item()
        )
        total_correct += int(logits.argmax(-1).eq(y).sum().item())
        total_tokens += int(y.numel())
    seconds = time.perf_counter() - started
    ce = total_nll / max(1, total_tokens)
    return {
        "tokens": total_tokens,
        "ce": ce,
        "bpc": ce / math.log(2.0),
        "top1_accuracy": total_correct / max(1, total_tokens),
        "seconds": seconds,
        "tokens_per_second": total_tokens / max(seconds, 1.0e-9),
    }


@torch.no_grad()
def evaluate_diffusion(
    model: DiffusionModel,
    discovery_ids: torch.Tensor,
    starts: np.ndarray,
    codebook: torch.Tensor,
    arm: str,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    step_grid = (1,) if arm == "ONESHOT58" else EVAL_DENOISE_STEPS
    rows: dict[int, list[dict[str, float | int]]] = {
        steps: [] for steps in step_grid
    }
    elapsed = {steps: 0.0 for steps in step_grid}
    for offset in range(0, len(starts), BATCH_SIZE):
        x, y = make_batch(discovery_ids, starts[offset : offset + BATCH_SIZE], device)
        context = model.body(x).reshape(-1, HIDDEN)
        flat_targets = y.reshape(-1)
        for steps in step_grid:
            for noise_seed in EVAL_NOISE_SEEDS:
                generator = torch.Generator(device=device).manual_seed(
                    noise_seed + offset * 101 + steps
                )
                started = time.perf_counter()
                analog = sample_clean_code(
                    model.head, context, steps=steps, generator=generator
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed[steps] += time.perf_counter() - started
                rows[steps].append(
                    hard_code_metrics(analog, flat_targets, codebook)
                )
    return {
        "likelihood_note": (
            "Diffusion has no tractable token likelihood here; no diffusion BPC is claimed."
        ),
        "noise_seeds": list(EVAL_NOISE_SEEDS),
        "steps": {
            str(steps): merge_hard_metrics(rows[steps], elapsed[steps])
            for steps in step_grid
        },
    }


def half_life_report(model: nn.Module) -> dict[str, float]:
    values = []
    for block in model.body.blocks:
        effective_w = block.time_mix.effective_w().detach().cpu().numpy()
        values.append(-math.log(2.0) / effective_w)
    half_lives = np.concatenate(values)
    return {
        "median": float(np.median(half_lives)),
        "frac_5_50": float(((half_lives >= 5.0) & (half_lives <= 50.0)).mean()),
        "frac_lt2": float((half_lives < 2.0).mean()),
        "max": float(half_lives.max()),
    }


def train_arm(
    arm: str,
    input_table: torch.Tensor,
    target_codebook: torch.Tensor | None,
    train_ids: torch.Tensor,
    discovery_ids: torch.Tensor,
    train_starts: np.ndarray,
    eval_starts: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    model = build_model(arm, input_table).to(device)
    body_initial_sha = module_sha256(model.body)
    model_initial_sha = module_sha256(model)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    head_parameters = sum(parameter.numel() for parameter in model.head.parameters())
    initial_half_life = half_life_report(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.95),
    )
    losses: list[float] = []
    gradients: list[float] = []
    model.train()
    started = time.perf_counter()
    for step, starts in enumerate(train_starts):
        x, y = make_batch(train_ids, starts, device)
        if arm == "SOFTMAX":
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
        else:
            assert isinstance(model, DiffusionModel)
            assert target_codebook is not None
            loss = diffusion_training_loss(
                model,
                x,
                y,
                target_codebook,
                one_shot=arm == "ONESHOT58",
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP).item()
        )
        optimizer.step()
        losses.append(float(loss.detach().item()))
        gradients.append(gradient)
        if step == 0 or step + 1 == len(train_starts) or (step + 1) % 20 == 0:
            print(
                f"  [{arm}] {step + 1:>3}/{len(train_starts)} "
                f"loss={losses[-1]:.5f} grad={gradient:.4f}"
            )
    train_seconds = time.perf_counter() - started

    if arm == "SOFTMAX":
        evaluation: dict[str, Any] = evaluate_softmax(
            model, discovery_ids, eval_starts, device
        )
    else:
        assert isinstance(model, DiffusionModel)
        assert target_codebook is not None
        evaluation = evaluate_diffusion(
            model,
            discovery_ids,
            eval_starts,
            target_codebook,
            arm,
            device,
        )
    result = {
        "arm": arm,
        "parameters": parameters,
        "head_parameters": head_parameters,
        "body_initial_sha256": body_initial_sha,
        "model_initial_sha256": model_initial_sha,
        "train": {
            "steps": len(train_starts),
            "loss_first": losses[0],
            "loss_final": losses[-1],
            "loss_drop": losses[0] - losses[-1],
            "peak_preclip_gradient": max(gradients),
            "finite": all(math.isfinite(value) for value in losses + gradients),
            "seconds": train_seconds,
        },
        "half_life_initial": initial_half_life,
        "half_life_final": half_life_report(model),
        "evaluation": evaluation,
    }
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def parameter_contract(table: torch.Tensor) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for arm in ARMS:
        model = build_model(arm, table)
        rows[arm] = {
            "total": sum(parameter.numel() for parameter in model.parameters()),
            "body": sum(parameter.numel() for parameter in model.body.parameters()),
            "head": sum(parameter.numel() for parameter in model.head.parameters()),
            "body_sha256": module_sha256(model.body),
            "model_sha256": module_sha256(model),
        }
        del model
    body_exact = len({row["body_sha256"] for row in rows.values()}) == 1
    softmax_head = rows["SOFTMAX"]["head"]
    head_ratios = {
        arm: row["head"] / softmax_head for arm, row in rows.items()
    }
    pass_match = all(0.90 <= ratio <= 1.10 for ratio in head_ratios.values())
    return {
        "arms": rows,
        "body_initial_exact": body_exact,
        "head_to_softmax_ratios": head_ratios,
        "head_match_within_10pct": pass_match,
        "pass": body_exact and pass_match,
    }


def judge(results: dict[str, Any], steps: int) -> dict[str, Any]:
    if steps < REGISTERED_STEPS:
        return {
            "pass": False,
            "verdict": "BUDGET_LIMITED_NO_VERDICT",
            "checks": {"registered_60_steps": False},
        }
    diffusion = results["DIFFUSION58_GLIM"]["evaluation"]["steps"]["8"]
    one_shot = results["ONESHOT58"]["evaluation"]["steps"]["1"]
    shuffled = results["DIFFUSION58_SHUFFLED"]["evaluation"]["steps"]["8"]
    id_control = results["DIFFUSION12_ID"]["evaluation"]["steps"]["8"]
    softmax = results["SOFTMAX"]["evaluation"]
    deltas = {
        "nearest_accuracy_vs_oneshot": (
            diffusion["nearest_token_accuracy"] - one_shot["nearest_token_accuracy"]
        ),
        "hamming_improvement_vs_oneshot": (
            one_shot["mean_nearest_hamming"] - diffusion["mean_nearest_hamming"]
        ),
        "nearest_accuracy_vs_shuffle": (
            diffusion["nearest_token_accuracy"] - shuffled["nearest_token_accuracy"]
        ),
        "hamming_improvement_vs_shuffle": (
            shuffled["mean_nearest_hamming"] - diffusion["mean_nearest_hamming"]
        ),
        "nearest_accuracy_gap_vs_softmax": (
            diffusion["nearest_token_accuracy"] - softmax["top1_accuracy"]
        ),
        "id12_minus_glim58_valid_rate": (
            id_control["strict_valid_rate"] - diffusion["strict_valid_rate"]
        ),
    }
    checks = {
        "all_finite": finite_tree(results),
        "iterative_beats_oneshot_accuracy_0.5pp": deltas[
            "nearest_accuracy_vs_oneshot"
        ]
        >= 0.005,
        "iterative_beats_oneshot_hamming_0.10": deltas[
            "hamming_improvement_vs_oneshot"
        ]
        >= 0.10,
        "real_glim_beats_shuffle_accuracy_0.5pp": deltas[
            "nearest_accuracy_vs_shuffle"
        ]
        >= 0.005,
        "real_glim_beats_shuffle_hamming_0.10": deltas[
            "hamming_improvement_vs_shuffle"
        ]
        >= 0.10,
        "strict_valid_rate_1pct": diffusion["strict_valid_rate"] >= 0.01,
        "within_2pp_of_softmax_top1": deltas[
            "nearest_accuracy_gap_vs_softmax"
        ]
        >= -0.02,
    }
    passed = all(checks.values())
    if id_control["strict_valid_rate"] >= diffusion["strict_valid_rate"] + 0.10:
        diagnosis = "SPARSE_58BIT_VALID_SET_BOTTLENECK"
    elif not checks["iterative_beats_oneshot_accuracy_0.5pp"]:
        diagnosis = "ITERATIVE_DENOISING_NO_GAIN"
    elif not checks["real_glim_beats_shuffle_accuracy_0.5pp"]:
        diagnosis = "GLIM_OUTPUT_GEOMETRY_NO_GAIN"
    elif not checks["strict_valid_rate_1pct"]:
        diagnosis = "INVALID_FRAME_COLLAPSE"
    else:
        diagnosis = "DIFFUSION58_CANDIDATE"
    return {
        "checks": checks,
        "deltas": deltas,
        "diagnosis": diagnosis,
        "pass": passed,
        "verdict": (
            "PASS_AUTHORIZE_GLIM4_02_BLOCK4_PROMOTION"
            if passed
            else "STOP_GLIM4_01_DIFFUSION58_SCOUT"
        ),
    }


def self_test() -> dict[str, Any]:
    seed_everything(SEED)
    synthetic_table = torch.zeros(VOCAB_SIZE, FRAME_BITS)
    synthetic_table[:, :ID_BITS] = id_codebook()
    parameters = parameter_contract(synthetic_table)
    context = torch.randn(7, HIDDEN)
    head = ConditionalDiffusionHead(FRAME_BITS)
    clean = torch.where(
        torch.rand(7, FRAME_BITS) > 0.5,
        torch.ones(7, FRAME_BITS),
        -torch.ones(7, FRAME_BITS),
    )
    noise = torch.randn_like(clean)
    t0 = torch.zeros(7)
    t1 = torch.ones(7)
    interpolated0 = (1.0 - t0[:, None]) * clean + t0[:, None] * noise
    interpolated1 = (1.0 - t1[:, None]) * clean + t1[:, None] * noise
    predicted = head(interpolated1, t1, context)
    sampled = sample_clean_code(head, context, steps=3, initial_noise=noise)
    oracle_ids = torch.arange(7)
    oracle_codebook = synthetic_table[:7]
    oracle_analog = oracle_codebook.mul(2.0).sub(1.0)
    oracle = hard_code_metrics(oracle_analog, oracle_ids, oracle_codebook)
    checks = {
        "id_bits_12": ID_BITS == 12,
        "parameter_contract": parameters["pass"],
        "t0_is_clean": torch.equal(interpolated0, clean),
        "t1_is_noise": torch.equal(interpolated1, noise),
        "head_shape": tuple(predicted.shape) == (7, FRAME_BITS),
        "sample_shape": tuple(sampled.shape) == (7, FRAME_BITS),
        "head_finite": bool(torch.isfinite(predicted).all().item()),
        "sample_finite": bool(torch.isfinite(sampled).all().item()),
        "oracle_exact": oracle["exact_target"] == 7,
        "oracle_valid": oracle["valid_frames"] == 7,
        "oracle_nearest": oracle["nearest_correct"] == 7,
    }
    return {
        "experiment": EXPERIMENT,
        "mode": "self-test",
        "checks": checks,
        "parameter_contract": parameters,
        "pass": all(checks.values()),
    }


def runtime_environment(device: torch.device) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def run_experiment(
    data_path: Path,
    checkpoint_path: Path,
    output_path: Path,
    steps: int,
    selected_arms: tuple[str, ...],
    device: torch.device,
) -> dict[str, Any]:
    if set(selected_arms) != set(ARMS):
        raise ContractError("a verdict requires all five registered arms")
    gpu_lock = assert_cuda_not_owned() if device.type == "cuda" else {
        "pass": True,
        "owner": None,
        "device": "cpu",
    }
    data_hash = sha256_file(data_path)
    checkpoint_hash = sha256_file(checkpoint_path)
    if data_hash != EXPECTED_DATA_SHA256:
        raise ContractError(f"data SHA drifted: {data_hash}")
    if checkpoint_hash != EXPECTED_CHECKPOINT_SHA256:
        raise ContractError(f"checkpoint SHA drifted: {checkpoint_hash}")

    table, vocab_chars, train_ids, discovery_ids, input_contract = load_inputs(
        data_path, checkpoint_path
    )
    shuffled, shuffle_contract = frequency_matched_ownership_shuffle(
        table, train_ids, vocab_chars
    )
    codebooks = {
        "ONESHOT58": table,
        "DIFFUSION12_ID": id_codebook(),
        "DIFFUSION58_GLIM": table,
        "DIFFUSION58_SHUFFLED": shuffled,
    }
    parameters = parameter_contract(table)
    if not parameters["pass"]:
        raise ContractError(f"parameter contract failed: {parameters}")
    train_starts = registered_train_starts(steps)
    eval_starts = registered_eval_starts()
    results: dict[str, Any] = {}
    experiment_started = time.perf_counter()
    for arm in ARMS:
        print(f"\n[GLIM4_01] arm={arm}")
        codebook = codebooks.get(arm)
        results[arm] = train_arm(
            arm,
            table.to(device),
            codebook.to(device) if codebook is not None else None,
            train_ids,
            discovery_ids,
            train_starts,
            eval_starts,
            device,
        )
    body_hashes = {row["body_initial_sha256"] for row in results.values()}
    if len(body_hashes) != 1:
        raise ContractError("arm bodies did not start identically")
    judgment = judge(results, steps)
    payload = {
        "experiment": EXPERIMENT,
        "status": "pass" if judgment["pass"] else "stop",
        "verdict": judgment["verdict"],
        "question": (
            "Can joint iterative denoising make the native GLIM58 output viable, "
            "beyond one-shot bits and beyond shuffled ownership?"
        ),
        "claim_boundary": (
            "m=1 output-algorithm scout; no diffusion BPC, blockwise speed, or "
            "GLIM60 performance claim"
        ),
        "config": {
            "steps": steps,
            "registered_steps": REGISTERED_STEPS,
            "train_chars": TRAIN_END,
            "discovery_chars": DISCOVERY_END - TRAIN_END,
            "sequence_length": SEQ_LEN,
            "batch_size": BATCH_SIZE,
            "hidden": HIDDEN,
            "layers": LAYERS,
            "vocab": VOCAB_SIZE,
            "glim_bits": FRAME_BITS,
            "minimal_id_bits": ID_BITS,
            "denoiser_width": DENOISER_WIDTH,
            "denoiser_blocks": DENOISER_BLOCKS,
            "training_seed": SEED,
            "evaluation_noise_seeds": list(EVAL_NOISE_SEEDS),
        },
        "environment": runtime_environment(device),
        "gpu_lock": gpu_lock,
        "source_hashes": {
            str(SCRIPT_PATH): sha256_file(SCRIPT_PATH),
            str(CARD_PATH): sha256_file(CARD_PATH),
            str(data_path): data_hash,
            str(checkpoint_path): checkpoint_hash,
        },
        "input_contract": input_contract,
        "shuffle_contract": shuffle_contract,
        "parameter_contract": parameters,
        "sample_contract": {
            "train_starts_sha256": hashlib.sha256(train_starts.tobytes()).hexdigest(),
            "eval_starts": eval_starts.tolist(),
        },
        "arms": results,
        "judgment": judgment,
        "elapsed_seconds": time.perf_counter() - experiment_started,
    }
    atomic_write_json(output_path, payload)
    return payload


def parse_arms(value: str) -> tuple[str, ...]:
    arms = tuple(item.strip() for item in value.split(",") if item.strip())
    unknown = sorted(set(arms) - set(ARMS))
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown arms: {unknown}")
    return arms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("self-test", "smoke", "run"), required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=REGISTERED_STEPS)
    parser.add_argument("--arms", type=parse_arms, default=ARMS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if args.mode == "self-test":
        result = self_test()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result["pass"]:
            raise SystemExit(1)
        return

    steps = 2 if args.mode == "smoke" else args.steps
    if steps < 1:
        raise SystemExit("--steps must be positive")
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but unavailable")
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    payload = run_experiment(
        args.data.resolve(),
        args.checkpoint.resolve(),
        args.output.resolve(),
        steps,
        args.arms,
        device,
    )
    print(f"\n[판정] {payload['verdict']}")
    print(f"[저장] {args.output.resolve()}")


if __name__ == "__main__":
    main()
