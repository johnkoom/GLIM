#!/usr/bin/env python3
"""GLIM 61P: fixed-58-bit small backbone tournament.

This is a direct-trigger probe, not a promoted GLIM mainline experiment.
It compares only the temporal backbone while fixing the vocabulary, 58-bit
frames, data order, projection, output head, optimizer, and evaluation sites.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


EXPERIMENT = "GLIM_61P_BACKBONE_TOURNAMENT"
STRUCT_DIM = 58
HIDDEN = 96
LAYERS = 2
SEQ_LEN = 128
BATCH_SIZE = 8
TRAIN_STEPS = 60
LEARNING_RATE = 2.0e-3
WEIGHT_DECAY = 0.01
DATA_CHARS = 500_000
TRAIN_CHARS = 450_000
HOLDOUT_COUNT = 24
SEED = 61001
TIME_LIMIT_SECONDS = 570.0
REFERENCE_CORPUS_CHARS = 962_723_852
XLSTM_DEFAULT_PATH = Path(r"C:\Users\kenlu\AppData\Local\Temp\glim61p_deps")
BACKBONES = ("rwkv", "hawk_rglru", "xlstm_mlstm", "hyena")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_korean_text(path: Path, limit: int) -> str:
    pieces: list[str] = []
    length = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            piece = f"{row['prompt'].strip()}\n{row['essay'].strip()}\n\n"
            pieces.append(piece)
            length += len(piece)
            if length >= limit:
                break
    text = "".join(pieces).replace("\r\n", "\n").replace("\r", "\n")
    if len(text) < limit:
        raise RuntimeError(f"source has only {len(text):,} extracted characters")
    text = text[:limit]
    hangul_rate = sum("가" <= ch <= "힣" for ch in text) / len(text)
    if hangul_rate < 0.45:
        raise RuntimeError(f"Korean input contract failed: Hangul rate={hangul_rate:.4f}")
    return text


def load_glim_contract(checkpoint_path: Path) -> tuple[torch.Tensor, str, dict]:
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False, mmap=True
    )
    table = checkpoint["model_state"]["glim_emb.struct_table"].float().contiguous()
    vocab_chars = checkpoint["vocab_chars"]
    metadata = checkpoint.get("metadata", {})
    if table.ndim != 2 or tuple(table.shape)[1] != STRUCT_DIM:
        raise RuntimeError(f"expected [vocab,58] table, got {tuple(table.shape)}")
    if len(vocab_chars) + 1 != table.shape[0]:
        raise RuntimeError("checkpoint vocabulary and frame table disagree")
    unique_values = set(float(x) for x in torch.unique(table).tolist())
    if not unique_values.issubset({-1.0, 0.0, 1.0}):
        raise RuntimeError(f"unexpected frame values: {sorted(unique_values)}")
    return table, vocab_chars, metadata


def encode_text(text: str, vocab_chars: str) -> torch.Tensor:
    char_to_id = {ch: idx + 1 for idx, ch in enumerate(vocab_chars)}
    return torch.tensor([char_to_id.get(ch, 0) for ch in text], dtype=torch.long)


def choose_holdouts(
    train_ids: torch.Tensor, val_ids: torch.Tensor, vocab_chars: str
) -> list[int]:
    vocab_size = len(vocab_chars) + 1
    train_counts = torch.bincount(train_ids, minlength=vocab_size)
    val_counts = torch.bincount(val_ids, minlength=vocab_size)
    candidates = []
    for token_id, ch in enumerate(vocab_chars, start=1):
        if not ("가" <= ch <= "힣"):
            continue
        tr = int(train_counts[token_id])
        va = int(val_counts[token_id])
        if tr >= 20 and va >= 3:
            candidates.append((tr, -va, token_id))
    candidates.sort()
    if len(candidates) < HOLDOUT_COUNT:
        raise RuntimeError(
            f"only {len(candidates)} Hangul characters satisfy holdout base rates"
        )
    return [token_id for _, _, token_id in candidates[:HOLDOUT_COUNT]]


def make_frequency_matched_shuffle(
    table: torch.Tensor,
    train_ids: torch.Tensor,
    vocab_chars: str,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    counts = torch.bincount(train_ids, minlength=table.shape[0]).tolist()
    groups: dict[tuple[bool, int], list[int]] = defaultdict(list)
    for token_id, ch in enumerate(vocab_chars, start=1):
        band = int(math.log2(counts[token_id] + 1))
        groups[("가" <= ch <= "힣", band)].append(token_id)
    rng = np.random.default_rng(seed)
    source_row = torch.arange(table.shape[0], dtype=torch.long)
    for members in groups.values():
        if len(members) < 2:
            continue
        shuffled = np.asarray(members, dtype=np.int64)
        rng.shuffle(shuffled)
        if any(int(a) == int(b) for a, b in zip(members, shuffled)):
            shuffled = np.roll(shuffled, 1)
        source_row[torch.tensor(members)] = torch.tensor(shuffled.copy())
    relevant = torch.unique(train_ids)
    relevant = relevant[relevant != 0]
    changed_rate = float((source_row[relevant] != relevant).float().mean())
    if changed_rate < 0.90:
        raise RuntimeError(f"shuffle changed only {changed_rate:.3%} of used rows")
    return table[source_row].contiguous(), source_row, changed_rate


class GLIMProjection(nn.Module):
    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("struct_table", table.detach().clone().float())
        self.linear = nn.Linear(STRUCT_DIM, HIDDEN)
        self.norm = nn.LayerNorm(HIDDEN)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        frames = self.struct_table[token_ids]
        return self.norm(self.linear(frames))


class RWKVTimeMixing(nn.Module):
    """Small copy of the exact time-mixing equation used by GLIM50."""

    def __init__(self, dim: int, chunk_size: int = 16) -> None:
        super().__init__()
        self.mu_r = nn.Parameter(torch.full((dim,), 0.5))
        self.mu_k = nn.Parameter(torch.full((dim,), 0.5))
        self.mu_v = nn.Parameter(torch.full((dim,), 0.5))
        self.w_r = nn.Linear(dim, dim, bias=False)
        self.w_k = nn.Linear(dim, dim, bias=False)
        self.w_v = nn.Linear(dim, dim, bias=False)
        self.w_o = nn.Linear(dim, dim, bias=False)
        self.decay_parameter = nn.Parameter(torch.full((dim,), -0.5))
        self.chunk_size = chunk_size

    @staticmethod
    def _parallel_decay_scan(
        state: torch.Tensor, updates: torch.Tensor, decay: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, length, dim = updates.shape
        steps = torch.arange(length, device=updates.device, dtype=updates.dtype)
        decay_view = decay.view(1, 1, dim)
        delta = steps.view(length, 1) - steps.view(1, length) - 1
        valid = (delta >= 0).unsqueeze(-1)
        kernel = torch.pow(
            decay_view, delta.clamp_min(0).to(updates.dtype).unsqueeze(-1)
        )
        kernel = torch.where(valid, kernel, torch.zeros_like(kernel))
        previous = torch.einsum("bid,jid->bjd", updates, kernel)
        before = state.unsqueeze(1) * torch.pow(
            decay_view, steps.view(1, length, 1)
        ) + previous
        tail = torch.pow(
            decay_view, (length - 1 - steps).view(1, length, 1)
        )
        end = state * torch.pow(decay, length).view(1, dim)
        end = end + torch.sum(updates * tail, dim=1)
        return before, end

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        previous = torch.zeros_like(x)
        previous[:, 1:] = x[:, :-1]
        mix_r = torch.sigmoid(self.mu_r)
        mix_k = torch.sigmoid(self.mu_k)
        mix_v = torch.sigmoid(self.mu_v)
        receptance = torch.sigmoid(self.w_r(mix_r * x + (1 - mix_r) * previous))
        key = self.w_k(mix_k * x + (1 - mix_k) * previous)
        value = self.w_v(mix_v * x + (1 - mix_v) * previous)
        decay = torch.exp(torch.clamp(self.decay_parameter, max=-0.001))
        weight = torch.exp(
            torch.clamp(self.decay_parameter.view(1, 1, dim) + key, max=30.0)
        )
        weighted_value = weight * value
        numerator = torch.zeros(batch, dim, device=x.device, dtype=x.dtype)
        denominator = torch.zeros_like(numerator)
        output = torch.empty_like(x)
        for start in range(0, length, self.chunk_size):
            end = min(start + self.chunk_size, length)
            numerator_before, numerator = self._parallel_decay_scan(
                numerator, weighted_value[:, start:end], decay
            )
            denominator_before, denominator = self._parallel_decay_scan(
                denominator, weight[:, start:end], decay
            )
            output[:, start:end] = (
                numerator_before + weighted_value[:, start:end]
            ) / (denominator_before + weight[:, start:end] + 1e-8)
        return self.w_o(receptance * output)


class RWKVBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(HIDDEN)
        self.norm2 = nn.LayerNorm(HIDDEN)
        self.time_mix = RWKVTimeMixing(HIDDEN)
        self.channel_mix = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN * 4),
            nn.GELU(),
            nn.Linear(HIDDEN * 4, HIDDEN),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.time_mix(self.norm1(x))
        return x + self.channel_mix(self.norm2(x))


class RWKVBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([RWKVBlock() for _ in range(LAYERS)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class HawkBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        from transformers import RecurrentGemmaConfig
        from transformers.models.recurrent_gemma.modeling_recurrent_gemma import (
            RecurrentGemmaDecoderLayer,
        )

        config = RecurrentGemmaConfig(
            vocab_size=1,
            hidden_size=HIDDEN,
            lru_width=HIDDEN,
            intermediate_size=HIDDEN * 4,
            num_hidden_layers=LAYERS,
            block_types=["recurrent"] * LAYERS,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=HIDDEN // 4,
            conv1d_width=4,
            attention_window_size=SEQ_LEN,
            use_cache=False,
        )
        self.blocks = nn.ModuleList(
            [RecurrentGemmaDecoderLayer(config, idx) for idx in range(LAYERS)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        positions = torch.arange(length, device=x.device).unsqueeze(0).expand(batch, -1)
        cache_position = torch.arange(length, device=x.device)
        for block in self.blocks:
            block.temporal_block.rg_lru.recurrent_states = None
            block.temporal_block.conv1d_state = None
            x = block(
                x,
                position_ids=positions,
                attention_mask=None,
                cache_position=cache_position,
                use_cache=False,
            )
        return x


def import_xlstm(xlstm_path: Path):
    if not xlstm_path.exists():
        raise RuntimeError(
            f"official xlstm package missing at {xlstm_path}; install xlstm==2.0.5 there"
        )
    sys.path.insert(0, str(xlstm_path))
    original_is_available = torch.cuda.is_available
    # xlstm imports the unused sLSTM CUDA extension eagerly. Suppress that import-time
    # probe; mLSTM itself remains a normal PyTorch module and is moved to CUDA below.
    torch.cuda.is_available = lambda: False
    try:
        import xlstm
    finally:
        torch.cuda.is_available = original_is_available
    return xlstm


class XLSTMBackbone(nn.Module):
    def __init__(self, xlstm_path: Path) -> None:
        super().__init__()
        xlstm = import_xlstm(xlstm_path)
        layer_config = xlstm.mLSTMLayerConfig(
            conv1d_kernel_size=4,
            qkv_proj_blocksize=4,
            num_heads=4,
            proj_factor=1.0,
        )
        block_config = xlstm.mLSTMBlockConfig(mlstm=layer_config)
        stack_config = xlstm.xLSTMBlockStackConfig(
            mlstm_block=block_config,
            slstm_block=None,
            context_length=SEQ_LEN,
            num_blocks=LAYERS,
            embedding_dim=HIDDEN,
            add_post_blocks_norm=True,
            bias=False,
            dropout=0.0,
            slstm_at=[],
        )
        self.stack = xlstm.xLSTMBlockStack(stack_config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stack(x)


def causal_fft_convolution(values: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    length = values.shape[1]
    fft_length = 2 * length
    values_f = torch.fft.rfft(values.transpose(1, 2), n=fft_length)
    kernel_f = torch.fft.rfft(kernel[:, :length], n=fft_length)
    output = torch.fft.irfft(values_f * kernel_f.unsqueeze(0), n=fft_length)
    return output[..., :length].transpose(1, 2)


class HyenaBlock(nn.Module):
    """Minimal Hyena-style gated long-convolution block, not full Safari code."""

    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(HIDDEN)
        self.in_proj = nn.Linear(HIDDEN, HIDDEN * 3)
        self.short_conv = nn.Conv1d(
            HIDDEN * 3,
            HIDDEN * 3,
            kernel_size=3,
            padding=2,
            groups=HIDDEN * 3,
        )
        self.long_filter = nn.Parameter(torch.randn(HIDDEN, SEQ_LEN) * 0.01)
        self.filter_decay = nn.Parameter(torch.linspace(0.0, -4.0, SEQ_LEN))
        self.out_proj = nn.Linear(HIDDEN, HIDDEN)
        self.norm2 = nn.LayerNorm(HIDDEN)
        self.mlp = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN * 4),
            nn.GELU(),
            nn.Linear(HIDDEN * 4, HIDDEN),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[1]
        projected = self.in_proj(self.norm1(x)).transpose(1, 2)
        projected = self.short_conv(projected)[..., :length].transpose(1, 2)
        gate1, gate2, values = projected.chunk(3, dim=-1)
        kernel = self.long_filter[:, :length] * torch.exp(self.filter_decay[:length])
        mixed = torch.sigmoid(gate1) * causal_fft_convolution(values, kernel)
        mixed = mixed * torch.sigmoid(gate2)
        x = x + self.out_proj(mixed)
        return x + self.mlp(self.norm2(x))


class HyenaBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([HyenaBlock() for _ in range(LAYERS)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class TinyGLIMLM(nn.Module):
    def __init__(self, table: torch.Tensor, backbone_name: str, xlstm_path: Path) -> None:
        super().__init__()
        self.projection = GLIMProjection(table)
        if backbone_name == "rwkv":
            self.backbone = RWKVBackbone()
        elif backbone_name == "hawk_rglru":
            self.backbone = HawkBackbone()
        elif backbone_name == "xlstm_mlstm":
            self.backbone = XLSTMBackbone(xlstm_path)
        elif backbone_name == "hyena":
            self.backbone = HyenaBackbone()
        else:
            raise ValueError(backbone_name)
        self.head = nn.Linear(HIDDEN, table.shape[0])
        self.reset_shared_parameters()

    def reset_shared_parameters(self) -> None:
        generator = torch.Generator(device="cpu").manual_seed(61123)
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


def make_batch(
    raw_ids: torch.Tensor,
    starts: Iterable[int],
    heldout_ids: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    windows = torch.stack([raw_ids[start : start + SEQ_LEN + 1] for start in starts])
    x = windows[:, :-1].clone()
    y = windows[:, 1:].clone()
    heldout_x = torch.isin(x, heldout_ids)
    heldout_y = torch.isin(y, heldout_ids)
    x[heldout_x] = 0
    y[heldout_y] = -100
    return x.to(device), y.to(device)


def make_eval_batch(
    raw_ids: torch.Tensor,
    starts: Iterable[int],
    heldout_ids: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    windows = torch.stack([raw_ids[start : start + SEQ_LEN + 1] for start in starts])
    x = windows[:, :-1].clone()
    y = windows[:, 1:].clone()
    heldout_y = torch.isin(y, heldout_ids)
    rare_mask = torch.isin(x, heldout_ids) & ~heldout_y
    y[heldout_y] = -100
    return x.to(device), y.to(device), rare_mask.to(device)


@torch.no_grad()
def evaluate_bpc(
    model: TinyGLIMLM,
    raw_ids: torch.Tensor,
    starts: list[int],
    heldout_ids: torch.Tensor,
    device: torch.device,
    rare_only: bool,
    batch_size: int = 16,
) -> tuple[float, int]:
    model.eval()
    loss_sum = 0.0
    count = 0
    for offset in range(0, len(starts), batch_size):
        batch_starts = starts[offset : offset + batch_size]
        x, y, rare_mask = make_eval_batch(raw_ids, batch_starts, heldout_ids, device)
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
    if count == 0:
        return float("nan"), 0
    return (loss_sum / count) / math.log(2.0), count


def direct_activation_probe(
    model: TinyGLIMLM,
    train_ids: torch.Tensor,
    starts: np.ndarray,
    heldout_ids: torch.Tensor,
    device: torch.device,
) -> dict:
    model.train()
    x, y = make_batch(train_ids, starts.tolist(), heldout_ids, device)
    model.zero_grad(set_to_none=True)
    projected, hidden = model.hidden(x)
    logits = model.head(hidden)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100
    )
    loss.backward()
    grad_square = 0.0
    for parameter in model.backbone.parameters():
        if parameter.grad is not None:
            grad_square += float(parameter.grad.detach().float().square().sum().cpu())
    result = {
        "loss_bpc": float(loss.detach().cpu()) / math.log(2.0),
        "activation_delta_mean_abs": float((hidden - projected).detach().abs().mean().cpu()),
        "backbone_grad_norm": math.sqrt(grad_square),
        "finite": bool(torch.isfinite(loss).item() and math.isfinite(grad_square)),
        "input_dtype": str(x.dtype),
        "input_container": "list[int] -> torch.long tensor",
        "frame_width": int(model.projection.struct_table.shape[1]),
    }
    model.zero_grad(set_to_none=True)
    return result


def train_arm(
    model: TinyGLIMLM,
    train_ids: torch.Tensor,
    train_starts: np.ndarray,
    heldout_ids: torch.Tensor,
    device: torch.device,
    steps: int,
    global_start: float,
) -> dict:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    model.train()
    loss_trace = []
    valid_characters = 0
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(steps):
        if time.perf_counter() - global_start > TIME_LIMIT_SECONDS:
            raise TimeoutError("global 570 second direct-trigger limit reached")
        x, y = make_batch(train_ids, train_starts[step].tolist(), heldout_ids, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_trace.append(float(loss.detach().cpu()) / math.log(2.0))
        valid_characters += int(y.ne(-100).sum().cpu())
    elapsed = time.perf_counter() - started
    peak_memory = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    return {
        "steps": steps,
        "loss_bpc_first": loss_trace[0],
        "loss_bpc_last": loss_trace[-1],
        "loss_bpc_mean_last_10": float(np.mean(loss_trace[-10:])),
        "characters": valid_characters,
        "elapsed_seconds": elapsed,
        "characters_per_second": valid_characters / max(elapsed, 1e-9),
        "gpu_peak_bytes": peak_memory,
    }


def decode_ids(ids: list[int], vocab_chars: str) -> str:
    return "".join(vocab_chars[token_id - 1] if token_id > 0 else "�" for token_id in ids)


@torch.no_grad()
def greedy_generate(
    model: TinyGLIMLM,
    prompt: str,
    vocab_chars: str,
    device: torch.device,
    new_characters: int = 48,
) -> dict:
    char_to_id = {ch: idx + 1 for idx, ch in enumerate(vocab_chars)}
    ids = [char_to_id.get(ch, 0) for ch in prompt]
    model.eval()
    generated: list[int] = []
    for _ in range(new_characters):
        context = ids[-SEQ_LEN:]
        x = torch.tensor(context, dtype=torch.long, device=device).unsqueeze(0)
        next_id = int(model(x)[0, -1].argmax().item())
        ids.append(next_id)
        generated.append(next_id)
    text = decode_ids(generated, vocab_chars)
    trigrams = [text[i : i + 3] for i in range(max(0, len(text) - 2))]
    repetition = 1.0 - len(set(trigrams)) / max(1, len(trigrams))
    unique_ratio = len(set(text)) / max(1, len(text))
    valid_ratio = sum(ch != "�" for ch in text) / max(1, len(text))
    return {
        "prompt": prompt,
        "generated": text,
        "trigram_repetition_rate": repetition,
        "unique_character_ratio": unique_ratio,
        "valid_character_ratio": valid_ratio,
    }


def count_parameters(module: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in module.parameters())
    body = sum(parameter.numel() for parameter in module.backbone.parameters())
    return total, body


def build_eval_starts(val_ids: torch.Tensor, heldout_ids: torch.Tensor) -> tuple[list[int], list[int]]:
    last_start = len(val_ids) - SEQ_LEN - 1
    regular = np.linspace(0, last_start, num=64, dtype=np.int64).tolist()
    rare_positions = torch.where(
        torch.isin(val_ids[:-1], heldout_ids)
        & ~torch.isin(val_ids[1:], heldout_ids)
    )[0].tolist()
    rare_starts = []
    seen = set()
    for position in rare_positions:
        start = max(0, min(last_start, position - SEQ_LEN // 2))
        if start not in seen:
            rare_starts.append(start)
            seen.add(start)
    if len(rare_positions) < 32:
        raise RuntimeError(f"rare evaluation has only {len(rare_positions)} token sites")
    return regular, rare_starts


def run_arm(
    backbone_name: str,
    condition: str,
    table: torch.Tensor,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    train_starts: np.ndarray,
    regular_eval_starts: list[int],
    rare_eval_starts: list[int],
    heldout_ids: torch.Tensor,
    vocab_chars: str,
    device: torch.device,
    steps: int,
    xlstm_path: Path,
    global_start: float,
    do_generation: bool,
) -> dict:
    seed_everything(SEED + BACKBONES.index(backbone_name) * 100)
    arm_started = time.perf_counter()
    model = TinyGLIMLM(table, backbone_name, xlstm_path).to(device)
    total_params, body_params = count_parameters(model)
    direct = direct_activation_probe(
        model, train_ids, train_starts[0], heldout_ids, device
    )
    initial_bpc, initial_tokens = evaluate_bpc(
        model,
        val_ids,
        regular_eval_starts,
        heldout_ids,
        device,
        rare_only=False,
    )
    training = train_arm(
        model,
        train_ids,
        train_starts,
        heldout_ids,
        device,
        steps,
        global_start,
    )
    final_bpc, final_tokens = evaluate_bpc(
        model,
        val_ids,
        regular_eval_starts,
        heldout_ids,
        device,
        rare_only=False,
    )
    rare_bpc, rare_tokens = evaluate_bpc(
        model,
        val_ids,
        rare_eval_starts,
        heldout_ids,
        device,
        rare_only=True,
    )
    generation = None
    if do_generation:
        generation = greedy_generate(
            model, "인공지능 기술은", vocab_chars, device
        )
    improvement = initial_bpc - final_bpc
    direct_pass = bool(
        direct["finite"]
        and direct["frame_width"] == 58
        and direct["activation_delta_mean_abs"] > 1e-4
        and direct["backbone_grad_norm"] > 1e-6
        and improvement >= 0.05
        and rare_tokens >= 32
    )
    result = {
        "backbone": backbone_name,
        "condition": condition,
        "implementation": {
            "rwkv": "GLIM50 exact time-mixing equation, reduced width/depth",
            "hawk_rglru": "transformers.RecurrentGemmaDecoderLayer, recurrent blocks only",
            "xlstm_mlstm": "official xlstm 2.0.5 mLSTM block stack",
            "hyena": "minimal Hyena-style gated long convolution; not full Safari model",
        }[backbone_name],
        "parameters_total": total_params,
        "parameters_backbone": body_params,
        "direct_activation": direct,
        "initial_validation_bpc": initial_bpc,
        "final_validation_bpc": final_bpc,
        "validation_bpc_improvement": improvement,
        "validation_tokens": final_tokens,
        "unseen_context_bpc": rare_bpc,
        "unseen_context_tokens": rare_tokens,
        "training": training,
        "generation": generation,
        "direct_gate_pass": direct_pass,
        "arm_elapsed_seconds": time.perf_counter() - arm_started,
    }
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def summarize_promotions(arms: list[dict]) -> dict:
    paired = defaultdict(dict)
    for arm in arms:
        paired[arm["backbone"]][arm["condition"]] = arm
    if "rwkv" not in paired or "true" not in paired["rwkv"]:
        return {"error": "RWKV true baseline missing", "promoted": []}
    baseline = paired["rwkv"]["true"]
    promoted = []
    decisions = {}
    for backbone in BACKBONES:
        if backbone not in paired or not {"true", "shuffle"}.issubset(paired[backbone]):
            decisions[backbone] = {"decision": "incomplete"}
            continue
        true = paired[backbone]["true"]
        shuffle = paired[backbone]["shuffle"]
        structural_delta = shuffle["unseen_context_bpc"] - true["unseen_context_bpc"]
        generation_repeat = (
            true["generation"]["trigram_repetition_rate"]
            if true["generation"] is not None
            else float("nan")
        )
        baseline_repeat = (
            baseline["generation"]["trigram_repetition_rate"]
            if baseline["generation"] is not None
            else float("nan")
        )
        checks = {
            "both_direct_gates": true["direct_gate_pass"] and shuffle["direct_gate_pass"],
            "overall_bpc_within_0.02": true["final_validation_bpc"] <= baseline["final_validation_bpc"] + 0.02,
            "unseen_bpc_better_by_0.02": true["unseen_context_bpc"] <= baseline["unseen_context_bpc"] - 0.02,
            "matched_shuffle_advantage_0.02": structural_delta >= 0.02,
            "repetition_not_worse_0.05": generation_repeat <= baseline_repeat + 0.05,
        }
        passes = backbone != "rwkv" and all(checks.values())
        if passes:
            promoted.append(backbone)
        decisions[backbone] = {
            "decision": "promote_to_multiseed" if passes else ("baseline" if backbone == "rwkv" else "reject_or_hold"),
            "checks": checks,
            "matched_shuffle_unseen_bpc_delta": structural_delta,
            "overall_bpc_delta_vs_rwkv": true["final_validation_bpc"] - baseline["final_validation_bpc"],
            "unseen_bpc_delta_vs_rwkv": true["unseen_context_bpc"] - baseline["unseen_context_bpc"],
        }
    return {"promoted": promoted, "decisions": decisions}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("preflight", "run"), default="preflight")
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt")
    )
    parser.add_argument("--xlstm-path", type=Path, default=XLSTM_DEFAULT_PATH)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    global_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("61P time budget requires CUDA")
    torch.set_float32_matmul_precision("high")
    steps = 1 if args.mode == "preflight" else TRAIN_STEPS
    output_path = args.output or Path(
        "GLIM_61P_BACKBONE_TOURNAMENT_PREFLIGHT.json"
        if args.mode == "preflight"
        else "GLIM_61P_BACKBONE_TOURNAMENT_RESULTS.json"
    )

    table, vocab_chars, checkpoint_metadata = load_glim_contract(args.checkpoint)
    text = extract_korean_text(args.data, DATA_CHARS)
    ids = encode_text(text, vocab_chars)
    train_ids = ids[:TRAIN_CHARS]
    val_ids = ids[TRAIN_CHARS:]
    heldout = choose_holdouts(train_ids, val_ids, vocab_chars)
    heldout_tensor = torch.tensor(heldout, dtype=torch.long)
    shuffled_table, permutation, changed_rate = make_frequency_matched_shuffle(
        table, train_ids, vocab_chars, SEED + 7
    )
    regular_starts, rare_starts = build_eval_starts(val_ids, heldout_tensor)
    rng = np.random.default_rng(SEED + 11)
    train_starts = rng.integers(
        0,
        len(train_ids) - SEQ_LEN - 1,
        size=(steps, BATCH_SIZE),
        dtype=np.int64,
    )
    if args.mode == "preflight":
        regular_starts = regular_starts[:2]
        rare_starts = rare_starts[:2]

    results = {
        "experiment": EXPERIMENT,
        "status": "running",
        "mode": args.mode,
        "started_unix": time.time(),
        "contract": {
            "data_path": str(args.data.resolve()),
            "data_sha256": sha256_file(args.data),
            "checkpoint_path": str(args.checkpoint.resolve()),
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "checkpoint_experiment": checkpoint_metadata.get("experiment_name"),
            "checkpoint_corpus_sha256": checkpoint_metadata.get("corpus_sha256"),
            "source_characters": DATA_CHARS,
            "reference_corpus_characters": REFERENCE_CORPUS_CHARS,
            "source_fraction_of_reference": DATA_CHARS / REFERENCE_CORPUS_CHARS,
            "train_characters": len(train_ids),
            "validation_characters": len(val_ids),
            "vocab_size": len(vocab_chars) + 1,
            "frame_width": int(table.shape[1]),
            "hangul_rate": sum("가" <= ch <= "힣" for ch in text) / len(text),
            "oov_rate": float(ids.eq(0).float().mean()),
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "sequence_length": SEQ_LEN,
            "batch_size": BATCH_SIZE,
            "steps_per_arm": steps,
            "seed": SEED,
            "holdout_ids": heldout,
            "holdout_characters": [vocab_chars[token_id - 1] for token_id in heldout],
            "rare_raw_sites": int(
                (
                    torch.isin(val_ids[:-1], heldout_tensor)
                    & ~torch.isin(val_ids[1:], heldout_tensor)
                ).sum()
            ),
            "shuffle_changed_used_row_rate": changed_rate,
            "shuffle_permutation_sha256": hashlib.sha256(
                permutation.numpy().tobytes()
            ).hexdigest(),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(device),
            "transformers": __import__("transformers").__version__,
            "xlstm": "2.0.5",
        },
        "arms": [],
        "errors": [],
    }

    print(json.dumps({"contract": results["contract"], "environment": results["environment"]}, ensure_ascii=False, indent=2))
    for backbone in BACKBONES:
        for condition, active_table in (("true", table), ("shuffle", shuffled_table)):
            print(f"\n[ARM] {backbone}/{condition} steps={steps}", flush=True)
            try:
                arm = run_arm(
                    backbone,
                    condition,
                    active_table,
                    train_ids,
                    val_ids,
                    train_starts,
                    regular_starts,
                    rare_starts,
                    heldout_tensor,
                    vocab_chars,
                    device,
                    steps,
                    args.xlstm_path,
                    global_start,
                    do_generation=(args.mode == "run" and condition == "true"),
                )
                results["arms"].append(arm)
                print(json.dumps(arm, ensure_ascii=False, indent=2), flush=True)
            except Exception as exc:
                error = {
                    "backbone": backbone,
                    "condition": condition,
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
                results["errors"].append(error)
                print(f"[ERROR] {error}", flush=True)
                if isinstance(exc, TimeoutError):
                    break
        if results["errors"] and results["errors"][-1]["type"] == "TimeoutError":
            break

    results["elapsed_seconds"] = time.perf_counter() - global_start
    results["status"] = "complete" if len(results["arms"]) == 8 and not results["errors"] else "incomplete"
    results["promotion"] = summarize_promotions(results["arms"])
    results["cost_ledger"] = {
        "wall_clock_seconds": results["elapsed_seconds"],
        "local_training_characters": sum(
            arm["training"]["characters"] for arm in results["arms"]
        ),
        "agents_total": 1,
        "subagents": 0,
        "llm_token_counts": "not exposed to local experiment process",
        "compression_count_for_parent_session": 1,
        "classification": "필수 탐색 + 직접발동 축소판",
    }
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[WROTE] {output_path.resolve()}")
    print(json.dumps(results["promotion"], ensure_ascii=False, indent=2))
    if results["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
