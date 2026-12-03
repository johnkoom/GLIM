"""GLIM-MoE-01: 글몸 비트 결정론적 전문가 분업 matched probe.

The file keeps the exact GLIM-J26 model definition so the tested backbone is
the real 58-bit GLIM -> RWKV forward path.  It freezes that backbone and trains
matched residual expert adapters with four routing arms: visible GLIM structure,
uniform token hash, shuffled structural assignment, and a small learned router.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def prepare_colab_drive() -> None:
    """Mount Google Drive when this cell runs in Colab."""
    try:
        from google.colab import drive
    except ImportError:
        return

    drive.mount("/content/drive", force_remount=False)


prepare_colab_drive()


EXPERIMENT_NAME = "glim_j_26_j05_to_clean2g_ep1"
EXPECTED_SOURCE_EXPERIMENT = "glim_j_05_longctx_1g_ep1"
EXPECTED_STAGE_LR = 3e-5
EXPECTED_CORPUS_BYTES = 2_345_562_482
EXPECTED_CORPUS_CHARACTERS = 962_723_852
EXPECTED_CORPUS_SHA256 = (
    "627178c29cd4faeeeb4709969c6716df390377e9912b509856dac5864cc50440"
)
EXPECTED_VOCAB_SHA256 = (
    "6d39417cfca39a6ddeea1f46ff20f06962083787b8a244ab9a4a5ec072b4d396"
)
EXPECTED_OOV_CHARACTERS = 873
EXPECTED_TOTAL_STEPS = 7_554

STRUCT_DIM = 58
DECAY_W_MAX = -0.001
HIDDEN = 512
N_LAYERS = 6
DROPOUT = 0.1
SCAN_CHUNK = 8
ORIGINAL_VOCAB_CHARS = 200_000_000
UNK_ID = 0


class GLIMFeatureProjection(nn.Module):
    """Exact checkpoint-family projection used by GLIM-J00/J05."""

    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STRUCT_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.net(frames)


class RWKVTimeMixing(nn.Module):
    """Exact checkpoint-family recurrent time-mixing operator."""

    def __init__(
        self,
        dim: int,
        scan_chunk: int,
        decay_w_max: float | None = None,
    ) -> None:
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.w = nn.Parameter(torch.ones(dim) * -0.5)
        self.chunk_size = max(1, int(scan_chunk))
        self.decay_w_max = float(
            DECAY_W_MAX if decay_w_max is None else decay_w_max
        )

    @staticmethod
    def _parallel_decay_scan(
        state: torch.Tensor, updates: torch.Tensor, decay: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, chunk_length, dim = updates.shape
        if chunk_length == 0:
            return updates, state
        steps = torch.arange(
            chunk_length, device=updates.device, dtype=updates.dtype
        )
        decay_view = decay.view(1, 1, dim)
        step_delta = (
            steps.view(chunk_length, 1) - steps.view(1, chunk_length) - 1
        )
        valid = (step_delta >= 0).unsqueeze(-1)
        local_kernel = torch.pow(
            decay_view,
            step_delta.clamp_min(0).to(updates.dtype).unsqueeze(-1),
        )
        local_kernel = torch.where(
            valid, local_kernel, torch.zeros_like(local_kernel)
        )
        local_previous = torch.einsum("bid,jid->bjd", updates, local_kernel)
        state_scale = torch.pow(
            decay_view, steps.view(1, chunk_length, 1)
        )
        state_before = state.unsqueeze(1) * state_scale + local_previous
        tail_scale = torch.pow(
            decay_view,
            (chunk_length - 1 - steps).view(1, chunk_length, 1),
        )
        state_end = (
            state * torch.pow(decay, chunk_length).view(1, dim)
            + torch.sum(updates * tail_scale, dim=1)
        )
        return state_before, state_end

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        previous = torch.zeros_like(x)
        previous[:, 1:] = x[:, :-1]
        mix_r = torch.sigmoid(self.mu_r)
        mix_k = torch.sigmoid(self.mu_k)
        mix_v = torch.sigmoid(self.mu_v)
        receptance = torch.sigmoid(
            self.W_r(mix_r * x + (1 - mix_r) * previous)
        )
        key = self.W_k(mix_k * x + (1 - mix_k) * previous)
        value = self.W_v(mix_v * x + (1 - mix_v) * previous)

        work_dtype = (
            torch.float32
            if x.dtype in (torch.float16, torch.bfloat16)
            else x.dtype
        )
        decay = torch.exp(
            torch.clamp(self.w, max=self.decay_w_max)
        ).to(dtype=work_dtype)
        weight = torch.exp(
            torch.clamp(
                self.w.to(dtype=work_dtype).view(1, 1, dim)
                + key.to(dtype=work_dtype),
                max=30.0,
            )
        )
        weighted_value = weight * value.to(dtype=work_dtype)
        numerator = torch.zeros(
            batch, dim, device=x.device, dtype=work_dtype
        )
        denominator = torch.zeros(
            batch, dim, device=x.device, dtype=work_dtype
        )
        output = torch.empty(
            batch, length, dim, device=x.device, dtype=work_dtype
        )
        for start in range(0, length, self.chunk_size):
            end = min(start + self.chunk_size, length)
            value_chunk = weighted_value[:, start:end]
            weight_chunk = weight[:, start:end]
            numerator_before, numerator = self._parallel_decay_scan(
                numerator, value_chunk, decay
            )
            denominator_before, denominator = self._parallel_decay_scan(
                denominator, weight_chunk, decay
            )
            output[:, start:end] = (
                numerator_before + value_chunk
            ) / (denominator_before + weight_chunk + 1e-8)
        return self.W_o((receptance.to(work_dtype) * output).to(x.dtype))


class RWKVBlock(nn.Module):
    """Exact checkpoint-family residual RWKV block."""

    def __init__(
        self,
        dim: int,
        dropout: float,
        scan_chunk: int,
        decay_w_max: float | None = None,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.tm = RWKVTimeMixing(dim, scan_chunk, decay_w_max)
        self.cm = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.tm(self.ln1(x)))
        x = x + self.drop(self.cm(self.ln2(x)))
        return x


class GLIMLookupProjection(GLIMFeatureProjection):
    """Checkpoint-compatible v41 deterministic GLIM projection."""

    def __init__(self, struct_table: torch.Tensor) -> None:
        super().__init__(HIDDEN, DROPOUT)
        self.register_buffer("struct_table", struct_table.detach().clone().float())

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        return super().forward(self.struct_table[char_ids])


class GLIMLongContextLM(nn.Module):
    def __init__(self, struct_table: torch.Tensor) -> None:
        super().__init__()
        vocab_size = int(struct_table.shape[0])
        self.glim_emb = GLIMLookupProjection(struct_table)
        self.blocks = nn.ModuleList(
            [RWKVBlock(HIDDEN, DROPOUT, SCAN_CHUNK) for _ in range(N_LAYERS)]
        )
        self.head = nn.Linear(HIDDEN, vocab_size)

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.glim_emb(char_ids)
        for block in self.blocks:
            hidden = block(hidden)
        return self.head(hidden)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_drive_save(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    local_tmp = Path("/content/GLIM/checkpoints/.glim_j26_checkpoint.tmp.pt")
    destination_tmp = destination.with_name(destination.name + ".uploading")
    local_tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.save(payload, local_tmp)
        shutil.copy2(local_tmp, destination_tmp)
        os.replace(destination_tmp, destination)
    finally:
        local_tmp.unlink(missing_ok=True)


def append_event(path: Path | None, event: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    enriched = {"time_unix": time.time(), **event}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(enriched, ensure_ascii=False) + "\n")


def state_dict_from_payload(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("model_state", "state_dict", "model"):
            candidate = payload.get(key)
            if isinstance(candidate, dict):
                return candidate
        if payload and all(isinstance(value, torch.Tensor) for value in payload.values()):
            return payload
    raise ValueError("checkpoint does not contain a model state dict")


def normalized_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    normalized: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        clean = key
        for prefix in ("_orig_mod.", "module."):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
        normalized[clean] = value
    return normalized


def reconstruct_vocab(corpus_path: Path) -> tuple[list[str], str]:
    with corpus_path.open("r", encoding="utf-8") as handle:
        original_text = handle.read(ORIGINAL_VOCAB_CHARS)
    chars = sorted(set(original_text))
    del original_text
    digest = hashlib.sha256("".join(chars).encode("utf-8")).hexdigest()
    return chars, digest


def encode_full_corpus(
    corpus_path: Path, chars: list[str]
) -> tuple[np.ndarray, dict[str, Any]]:
    lookup = np.zeros(0x110000, dtype=np.int32)
    for token_id, char in enumerate(chars, start=1):
        lookup[ord(char)] = token_id

    with corpus_path.open("r", encoding="utf-8") as handle:
        text = handle.read()
    unicode_codes = np.frombuffer(text.encode("utf-32-le"), dtype="<u4")
    ids = lookup[unicode_codes]
    oov_count = int(np.count_nonzero(ids == UNK_ID))
    stats = {
        "characters": int(ids.size),
        "bytes": int(corpus_path.stat().st_size),
        "oov_characters": oov_count,
        "oov_rate": float(oov_count / max(1, ids.size)),
    }
    del text, unicode_codes, lookup
    return ids, stats


def make_windows(
    corpus_length: int, seq_len: int, validation_windows: int, seed: int
) -> tuple[np.ndarray, np.ndarray, int]:
    split = int(corpus_length * 0.9)
    train_starts = np.arange(0, split - seq_len, seq_len, dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(train_starts)

    val_first = split
    val_last = corpus_length - seq_len - 1
    available = max(0, val_last - val_first + 1)
    sample_count = min(validation_windows, available)
    if sample_count <= 0:
        raise ValueError("corpus is too short for requested sequence length")
    val_starts = np.linspace(
        val_first, val_last, num=sample_count, dtype=np.int64
    )
    return train_starts, val_starts, split


def pack_batch(
    ids: np.ndarray, starts: np.ndarray, seq_len: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = np.arange(seq_len + 1, dtype=np.int64)
    sequences = ids[starts[:, None] + offsets[None, :]]
    tensor = torch.from_numpy(sequences.astype(np.int64, copy=False)).to(
        device=device, non_blocking=True
    )
    return tensor[:, :-1], tensor[:, 1:]


def autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def decay_summary(model: GLIMLongContextLM) -> dict[str, float]:
    raw_w = torch.cat([block.tm.w.detach().float().cpu() for block in model.blocks])
    clamped = torch.clamp(raw_w, max=DECAY_W_MAX)
    half_life = -math.log(2.0) / clamped
    return {
        "ceiling_w": float(DECAY_W_MAX),
        "raw_w_max": float(raw_w.max()),
        "median_half_life": float(half_life.median()),
        "p90_half_life": float(torch.quantile(half_life, 0.9)),
        "max_half_life": float(half_life.max()),
        "fraction_at_or_above_ceiling": float(
            (raw_w >= DECAY_W_MAX).float().mean()
        ),
    }


@torch.no_grad()
def evaluate_lm(
    model: GLIMLongContextLM,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    segment_sums = np.zeros(3, dtype=np.float64)
    segment_counts = np.zeros(3, dtype=np.int64)
    boundaries = (0, seq_len // 3, (2 * seq_len) // 3, seq_len)

    for offset in range(0, len(starts), batch_size):
        batch_starts = starts[offset : offset + batch_size]
        x, y = pack_batch(ids, batch_starts, seq_len, device)
        with autocast_context(device):
            logits = model(x)
        token_loss = F.cross_entropy(
            logits.float().transpose(1, 2), y, reduction="none"
        )
        total_loss += float(token_loss.sum())
        total_tokens += int(token_loss.numel())
        for segment in range(3):
            left, right = boundaries[segment], boundaries[segment + 1]
            values = token_loss[:, left:right]
            segment_sums[segment] += float(values.sum())
            segment_counts[segment] += int(values.numel())

    mean_ce = total_loss / max(1, total_tokens)
    return {
        "ce": mean_ce,
        "ppl": float(math.exp(min(mean_ce, 20.0))),
        "bpc": float(mean_ce / math.log(2.0)),
        "front_ce": float(segment_sums[0] / max(1, segment_counts[0])),
        "middle_ce": float(segment_sums[1] / max(1, segment_counts[1])),
        "back_ce": float(segment_sums[2] / max(1, segment_counts[2])),
    }


def make_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    minimum_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    def factor(step: int) -> float:
        if step < warmup_steps:
            return max(1e-4, (step + 1) / max(1, warmup_steps))
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return minimum_ratio + (1.0 - minimum_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def make_optimizer(
    model: nn.Module, learning_rate: float, weight_decay: float
) -> torch.optim.Optimizer:
    try:
        return torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            fused=True,
        )
    except TypeError:
        return torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )


def is_cuda_oom(error: BaseException) -> bool:
    return isinstance(error, torch.OutOfMemoryError) or (
        "out of memory" in str(error).lower()
    )


def microbatch_candidates(global_batch_size: int, requested: int) -> list[int]:
    if requested > 0:
        if requested > global_batch_size:
            raise ValueError("micro batch cannot exceed the global batch")
        return [requested]
    preferred = (64, 56, 48, 40, 32, 24, 16, 12, 8, 4, 2, 1)
    candidates = [size for size in preferred if size <= global_batch_size]
    if global_batch_size not in candidates:
        candidates.insert(0, global_batch_size)
    return candidates


def select_train_microbatch(
    model: GLIMLongContextLM,
    reset_state: dict[str, torch.Tensor],
    ids: np.ndarray,
    train_starts: np.ndarray,
    seq_len: int,
    global_batch_size: int,
    requested_microbatch: int,
    learning_rate: float,
    weight_decay: float,
    max_grad_norm: float,
    seed: int,
    device: torch.device,
) -> int:
    """Pick the largest physical batch that survives a real optimizer step."""
    for candidate in microbatch_candidates(global_batch_size, requested_microbatch):
        optimizer: torch.optim.Optimizer | None = None
        x = y = logits = loss = None
        try:
            model.load_state_dict(reset_state, strict=True)
            model.train()
            optimizer = make_optimizer(model, learning_rate, weight_decay)
            optimizer.zero_grad(set_to_none=True)
            probe_starts = train_starts[:candidate]
            x, y = pack_batch(ids, probe_starts, seq_len, device)
            with autocast_context(device):
                logits = model(x)
                loss = F.cross_entropy(logits.transpose(1, 2), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            torch.cuda.synchronize(device)
            print(
                f"[AUTO-BATCH] selected micro={candidate} "
                f"accum={math.ceil(global_batch_size/candidate)}"
            )
            selected = candidate
        except RuntimeError as error:
            if not is_cuda_oom(error):
                raise
            print(f"[AUTO-BATCH] micro={candidate} OOM; trying smaller")
            selected = 0
        finally:
            model.zero_grad(set_to_none=True)
            del x, y, logits, loss, optimizer
            gc.collect()
            torch.cuda.empty_cache()
        if selected:
            model.load_state_dict(reset_state, strict=True)
            seed_everything(seed)
            return selected
    raise RuntimeError("J26 could not fit even micro-batch 1 on this GPU")


def evaluate_lm_adaptive(
    model: GLIMLongContextLM,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    requested_batch_size: int,
    device: torch.device,
) -> tuple[dict[str, float], int]:
    batch_size = max(1, requested_batch_size)
    while batch_size >= 1:
        try:
            result = evaluate_lm(model, ids, starts, seq_len, batch_size, device)
            return result, batch_size
        except RuntimeError as error:
            if not is_cuda_oom(error) or batch_size == 1:
                raise
            next_batch = max(1, batch_size // 2)
            print(f"[AUTO-EVAL] batch={batch_size} OOM; retrying {next_batch}")
            model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            batch_size = next_batch
    raise AssertionError("unreachable")


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def checkpoint_payload(
    model: GLIMLongContextLM,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    next_batch: int,
    metadata: dict[str, Any],
    loss_sum: float,
    measured_steps: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "rng_state": capture_rng_state(),
        "training_state": {
            "loss_sum": float(loss_sum),
            "measured_steps": int(measured_steps),
            "elapsed_seconds": float(elapsed_seconds),
        },
        "next_batch": int(next_batch),
        "metadata": metadata,
        "vocab_chars": metadata["vocab_chars"],
        "experiment_name": EXPERIMENT_NAME,
    }


def assert_preflight(corpus_path: Path, source_path: Path) -> tuple[str, str]:
    if not corpus_path.is_file():
        raise FileNotFoundError(corpus_path)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    actual_bytes = corpus_path.stat().st_size
    if actual_bytes != EXPECTED_CORPUS_BYTES:
        raise RuntimeError(
            f"J26 corpus byte mismatch: {actual_bytes} != {EXPECTED_CORPUS_BYTES}"
        )
    corpus_sha = sha256_file(corpus_path)
    if corpus_sha != EXPECTED_CORPUS_SHA256:
        raise RuntimeError(
            f"J26 corpus SHA256 mismatch: {corpus_sha} != {EXPECTED_CORPUS_SHA256}"
        )
    source_sha = sha256_file(source_path)
    return corpus_sha, source_sha


def train(args: argparse.Namespace) -> None:
    global DECAY_W_MAX
    seed_everything(args.seed)
    if args.mini_val_every <= 0:
        raise ValueError("mini-val-every must be positive")
    if args.mini_validation_windows <= 0:
        raise ValueError("mini-validation-windows must be positive")
    if not math.isclose(args.lr, EXPECTED_STAGE_LR, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError(
            f"J26 stage LR is locked: {args.lr} != {EXPECTED_STAGE_LR}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("J26 2G run requires a CUDA GPU")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    corpus_path = Path(args.corpus)
    source_path = Path(args.pretrained)
    output_path = Path(args.output)
    latest_path = Path(args.latest)
    event_path = Path(args.events) if args.events else None
    if output_path.exists() and not args.force:
        print(f"[SKIP] final checkpoint already exists: {output_path}")
        return

    corpus_sha, source_sha = assert_preflight(corpus_path, source_path)
    print(f"[CORPUS-SHA256] {corpus_sha}")
    print(f"[SOURCE-SHA256] {source_sha}")

    DECAY_W_MAX = -math.log(2.0) / args.seq_len
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory_bytes = int(torch.cuda.get_device_properties(0).total_memory)
    print(
        f"[J26] device={gpu_name} seq={args.seq_len} "
        f"vram_gib={gpu_memory_bytes/1024**3:.1f} "
        f"decay_ceiling={DECAY_W_MAX:.9f}"
    )

    source_payload = torch.load(source_path, map_location="cpu", weights_only=False)
    source_experiment = (
        source_payload.get("experiment_name", "unknown")
        if isinstance(source_payload, dict)
        else "unknown"
    )
    if source_experiment != EXPECTED_SOURCE_EXPERIMENT:
        raise RuntimeError(
            "J26 requires the completed J05 checkpoint: "
            f"{source_experiment!r} != {EXPECTED_SOURCE_EXPERIMENT!r}"
        )
    source_metadata = source_payload.get("metadata", {})
    if source_metadata.get("completed") is not True:
        raise RuntimeError("J26 source J05 checkpoint is not marked completed")
    if int(source_metadata.get("completed_steps", -1)) != int(
        source_metadata.get("total_steps", -2)
    ):
        raise RuntimeError("J26 source J05 checkpoint has incomplete training steps")
    source_state = normalized_state_dict(state_dict_from_payload(source_payload))
    struct_table = source_state["glim_emb.struct_table"]
    chars, vocab_hash = reconstruct_vocab(corpus_path)
    if vocab_hash != EXPECTED_VOCAB_SHA256:
        raise RuntimeError(
            f"J26 vocabulary SHA256 mismatch: {vocab_hash} != {EXPECTED_VOCAB_SHA256}"
        )
    if len(chars) + 1 != int(struct_table.shape[0]):
        raise RuntimeError(
            f"vocab mismatch: reconstructed={len(chars)+1}, "
            f"checkpoint={struct_table.shape[0]}"
        )

    model = GLIMLongContextLM(struct_table)
    incompatible = model.load_state_dict(source_state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(str(incompatible))
    model.to(device)
    initial_decay = decay_summary(model)
    print(f"[LOAD] exact tensors={len(source_state)} vocab={len(chars)+1}")
    print(f"[VOCAB] sha256={vocab_hash}")

    ids, corpus_stats = encode_full_corpus(corpus_path, chars)
    if corpus_stats["characters"] != EXPECTED_CORPUS_CHARACTERS:
        raise RuntimeError(
            "J26 corpus character mismatch: "
            f"{corpus_stats['characters']} != {EXPECTED_CORPUS_CHARACTERS}"
        )
    if corpus_stats["oov_characters"] != EXPECTED_OOV_CHARACTERS:
        raise RuntimeError(
            "J26 corpus OOV mismatch: "
            f"{corpus_stats['oov_characters']} != {EXPECTED_OOV_CHARACTERS}"
        )
    train_starts, val_starts, split = make_windows(
        len(ids), args.seq_len, args.validation_windows, args.seed
    )
    mini_validation_count = min(args.mini_validation_windows, len(val_starts))
    if mini_validation_count <= 0:
        raise ValueError("mini validation requires at least one window")
    mini_validation_indices = np.linspace(
        0,
        len(val_starts) - 1,
        num=mini_validation_count,
        dtype=np.int64,
    )
    mini_val_starts = val_starts[mini_validation_indices]
    complete_batches = len(train_starts) // args.batch_size
    train_starts = train_starts[: complete_batches * args.batch_size]
    total_steps = complete_batches
    if total_steps != EXPECTED_TOTAL_STEPS:
        raise RuntimeError(
            f"J26 total-step mismatch: {total_steps} != {EXPECTED_TOTAL_STEPS}"
        )
    print(
        f"[DATA] chars={len(ids):,} bytes={corpus_stats['bytes']:,} "
        f"oov={corpus_stats['oov_characters']:,} "
        f"({corpus_stats['oov_rate']:.9%})"
    )
    print(
        f"[DATA] train_split={split:,} windows={len(train_starts):,} "
        f"batches={total_steps:,} val_windows={len(val_starts):,}"
    )

    resume_preview: dict[str, Any] | None = None
    previous_microbatch_size: int | None = None
    if latest_path.exists() and not args.no_resume:
        resume_preview = torch.load(
            latest_path, map_location="cpu", weights_only=False
        )
        resume_preview_meta = resume_preview.get("metadata", {})
        if "train_microbatch_size" not in resume_preview_meta:
            raise RuntimeError("J26 latest checkpoint lacks train micro-batch metadata")
        previous_microbatch_size = int(
            resume_preview_meta["train_microbatch_size"]
        )
        same_gpu = (
            resume_preview_meta.get("gpu_name") == gpu_name
            and int(resume_preview_meta.get("gpu_memory_bytes", -1))
            == gpu_memory_bytes
        )
        manual_matches = args.micro_batch_size in (0, previous_microbatch_size)
        if same_gpu and manual_matches:
            train_microbatch_size = previous_microbatch_size
            print(f"[AUTO-BATCH] resume keeps micro={train_microbatch_size}")
        else:
            print(
                "[AUTO-BATCH] resume hardware/override changed; "
                "probing this runtime again"
            )
            train_microbatch_size = select_train_microbatch(
                model=model,
                reset_state=source_state,
                ids=ids,
                train_starts=train_starts,
                seq_len=args.seq_len,
                global_batch_size=args.batch_size,
                requested_microbatch=args.micro_batch_size,
                learning_rate=args.lr,
                weight_decay=args.weight_decay,
                max_grad_norm=args.max_grad_norm,
                seed=args.seed,
                device=device,
            )
    else:
        train_microbatch_size = select_train_microbatch(
            model=model,
            reset_state=source_state,
            ids=ids,
            train_starts=train_starts,
            seq_len=args.seq_len,
            global_batch_size=args.batch_size,
            requested_microbatch=args.micro_batch_size,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            max_grad_norm=args.max_grad_norm,
            seed=args.seed,
            device=device,
        )
    gradient_accumulation_steps = math.ceil(
        args.batch_size / train_microbatch_size
    )
    optimizer = make_optimizer(model, args.lr, args.weight_decay)
    scheduler = make_lr_scheduler(
        optimizer, total_steps, args.warmup_steps, args.minimum_lr_ratio
    )

    metadata: dict[str, Any] = {
        "experiment_name": EXPERIMENT_NAME,
        "source_checkpoint": str(source_path),
        "source_checkpoint_sha256": source_sha,
        "source_experiment": source_experiment,
        "expected_source_experiment": EXPECTED_SOURCE_EXPERIMENT,
        "source_optimizer_reused": False,
        "corpus_path": str(corpus_path),
        "corpus_sha256": corpus_sha,
        "expected_corpus_sha256": EXPECTED_CORPUS_SHA256,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "train_microbatch_size": train_microbatch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "auto_microbatch": args.micro_batch_size == 0,
        "previous_microbatch_size": previous_microbatch_size,
        "epochs": 1,
        "stride": args.seq_len,
        "train_windows": int(len(train_starts)),
        "total_steps": total_steps,
        "corpus": corpus_stats,
        "vocab_size": len(chars) + 1,
        "vocab_chars": "".join(chars),
        "vocab_sha256": vocab_hash,
        "new_character_policy": "map to existing UNK id 0",
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "minimum_lr_ratio": args.minimum_lr_ratio,
        "decay_ceiling_w": DECAY_W_MAX,
        "decay_target_half_life": args.seq_len,
        "initial_decay": initial_decay,
        "seed": args.seed,
        "gpu_name": gpu_name,
        "gpu_memory_bytes": gpu_memory_bytes,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "architecture_invariant": "J05 H512 L6 RWKV seq1792 GLIM projection",
        "training_stage": "J05 model-only warm start; fresh AdamW and cosine schedule",
        "changed_variable": (
            "performance continuation: J05 body -> cleaned 2G at lower LR"
        ),
        "claim_boundary": (
            "This is a cumulative-training performance candidate, not an isolated "
            "1G-versus-2G data-effect experiment. Completion does not establish "
            "scorer or official-leaderboard improvement."
        ),
        "mini_validation_windows": mini_validation_count,
        "mini_val_every": args.mini_val_every,
        "mini_validation_history": [],
    }

    start_batch = 0
    loss_sum = 0.0
    measured_steps = 0
    previous_elapsed = 0.0
    if resume_preview is not None:
        resume = resume_preview
        if resume.get("experiment_name") != EXPERIMENT_NAME:
            raise RuntimeError("latest checkpoint is not a J26 2G EP1 run")
        resume_meta = resume.get("metadata", {})
        required_equal = {
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "vocab_sha256": vocab_hash,
            "total_steps": total_steps,
            "source_checkpoint_sha256": source_sha,
            "expected_corpus_sha256": EXPECTED_CORPUS_SHA256,
        }
        mismatched = {
            key: (resume_meta.get(key), value)
            for key, value in required_equal.items()
            if resume_meta.get(key) != value
        }
        if mismatched:
            raise RuntimeError(f"latest checkpoint configuration mismatch: {mismatched}")
        model.load_state_dict(resume["model_state"], strict=True)
        optimizer.load_state_dict(resume["optimizer_state"])
        scheduler.load_state_dict(resume["scheduler_state"])
        if "rng_state" not in resume:
            raise RuntimeError("J26 latest checkpoint lacks RNG state")
        restore_rng_state(resume["rng_state"])
        training_state = resume.get("training_state", {})
        loss_sum = float(training_state.get("loss_sum", 0.0))
        measured_steps = int(training_state.get("measured_steps", 0))
        previous_elapsed = float(training_state.get("elapsed_seconds", 0.0))
        start_batch = int(resume["next_batch"])
        metadata["initial_validation"] = resume_meta["initial_validation"]
        metadata["eval_batch_size_used"] = int(
            resume_meta.get("eval_batch_size_used", args.eval_batch_size)
        )
        metadata["mini_validation_history"] = list(
            resume_meta.get("mini_validation_history", [])
        )
        print(f"[RESUME] next_batch={start_batch:,}/{total_steps:,}")
        append_event(
            event_path,
            {"event": "resume", "step": start_batch, "total_steps": total_steps},
        )
    else:
        initial_validation, eval_batch_size_used = evaluate_lm_adaptive(
            model,
            ids,
            val_starts,
            args.seq_len,
            args.eval_batch_size,
            device,
        )
        metadata["initial_validation"] = initial_validation
        metadata["eval_batch_size_used"] = eval_batch_size_used
        print("[VAL-before] " + json.dumps(initial_validation, ensure_ascii=False))
        append_event(
            event_path,
            {
                "event": "initial_validation",
                "metrics": initial_validation,
                "gpu_name": gpu_name,
                "gpu_memory_bytes": gpu_memory_bytes,
                "global_batch_size": args.batch_size,
                "train_microbatch_size": train_microbatch_size,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "total_steps": total_steps,
            },
        )

    def run_mini_validation(step: int, trigger: str) -> dict[str, Any]:
        was_training = model.training
        metrics, mini_eval_batch_size = evaluate_lm_adaptive(
            model,
            ids,
            mini_val_starts,
            args.seq_len,
            int(metadata["eval_batch_size_used"]),
            device,
        )
        if was_training:
            model.train()
        history = metadata["mini_validation_history"]
        if history:
            baseline_step = int(history[0]["step"])
            baseline_metrics = history[0]["metrics"]
        else:
            baseline_step = step
            baseline_metrics = metrics
        record = {
            "step": int(step),
            "trigger": trigger,
            "windows": int(len(mini_val_starts)),
            "eval_batch_size_used": int(mini_eval_batch_size),
            "baseline_step": baseline_step,
            "delta_ce_from_baseline": float(metrics["ce"] - baseline_metrics["ce"]),
            "delta_bpc_from_baseline": float(
                metrics["bpc"] - baseline_metrics["bpc"]
            ),
            "metrics": metrics,
        }
        history.append(record)
        print("[VAL-mini] " + json.dumps(record, ensure_ascii=False))
        append_event(event_path, {"event": "mini_validation", **record})
        return record

    if not metadata["mini_validation_history"]:
        run_mini_validation(start_batch, "baseline")

    milestone_steps = {
        max(1, round(total_steps * fraction)): label
        for fraction, label in ((0.25, "25pct"), (0.50, "50pct"), (0.75, "75pct"))
    }
    model.train()
    run_started = time.time()
    for batch_index in range(start_batch, total_steps):
        left = batch_index * args.batch_size
        starts = train_starts[left : left + args.batch_size]
        optimizer.zero_grad(set_to_none=True)
        global_step_loss = 0.0
        for micro_left in range(0, len(starts), train_microbatch_size):
            micro_starts = starts[
                micro_left : micro_left + train_microbatch_size
            ]
            x, y = pack_batch(ids, micro_starts, args.seq_len, device)
            micro_weight = len(micro_starts) / len(starts)
            with autocast_context(device):
                logits = model(x)
                micro_loss = F.cross_entropy(logits.transpose(1, 2), y)
            (micro_loss * micro_weight).backward()
            global_step_loss += float(micro_loss.detach()) * micro_weight
            del x, y, logits, micro_loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()

        loss_sum += global_step_loss
        measured_steps += 1
        step = batch_index + 1
        elapsed_total = previous_elapsed + (time.time() - run_started)
        if step == 1 or step % args.log_every == 0:
            current_elapsed = time.time() - run_started
            current_steps = step - start_batch
            rate = current_steps / max(current_elapsed, 1e-6)
            eta = (total_steps - step) / max(rate, 1e-6)
            print(
                f"[TRAIN] step={step:,}/{total_steps:,} "
                f"ce={loss_sum/max(1, measured_steps):.5f} "
                f"lr={scheduler.get_last_lr()[0]:.3e} "
                f"steps/s={rate:.3f} eta_h={eta/3600:.2f}"
            )

        should_run_mini_val = (
            step % args.mini_val_every == 0 and step < total_steps
        )
        if should_run_mini_val:
            run_mini_validation(step, "interval")
            elapsed_total = previous_elapsed + (time.time() - run_started)

        should_save_latest = step % args.save_every == 0 and step < total_steps
        milestone_label = milestone_steps.get(step)
        if should_save_latest or milestone_label is not None:
            metadata["last_saved_step"] = step
            metadata["elapsed_seconds"] = elapsed_total
            payload = checkpoint_payload(
                model,
                optimizer,
                scheduler,
                step,
                metadata,
                loss_sum,
                measured_steps,
                elapsed_total,
            )
            if should_save_latest:
                atomic_drive_save(payload, latest_path)
                print(f"[SAVE-latest] {latest_path} step={step:,}")
            if milestone_label is not None:
                milestone_path = output_path.with_name(
                    f"{output_path.stem}_{milestone_label}{output_path.suffix}"
                )
                if not milestone_path.exists():
                    atomic_drive_save(payload, milestone_path)
                    print(f"[SAVE-milestone] {milestone_path} step={step:,}")
            append_event(
                event_path,
                {
                    "event": "checkpoint",
                    "step": step,
                    "total_steps": total_steps,
                    "train_ce_running": loss_sum / max(1, measured_steps),
                    "lr": scheduler.get_last_lr()[0],
                    "train_microbatch_size": train_microbatch_size,
                    "gradient_accumulation_steps": gradient_accumulation_steps,
                    "elapsed_seconds": elapsed_total,
                },
            )

    final_validation, final_eval_batch_size = evaluate_lm_adaptive(
        model,
        ids,
        val_starts,
        args.seq_len,
        int(metadata["eval_batch_size_used"]),
        device,
    )
    elapsed_total = previous_elapsed + (time.time() - run_started)
    metadata["final_validation"] = final_validation
    metadata["final_eval_batch_size_used"] = final_eval_batch_size
    metadata["final_decay"] = decay_summary(model)
    metadata["train_ce"] = loss_sum / max(1, measured_steps)
    metadata["completed_steps"] = total_steps
    metadata["elapsed_seconds"] = elapsed_total
    metadata["completed"] = True
    final_payload = checkpoint_payload(
        model,
        optimizer,
        scheduler,
        total_steps,
        metadata,
        loss_sum,
        measured_steps,
        elapsed_total,
    )
    atomic_drive_save(final_payload, output_path)
    latest_path.unlink(missing_ok=True)
    append_event(
        event_path,
        {
            "event": "final",
            "step": total_steps,
            "validation": final_validation,
            "train_ce": metadata["train_ce"],
            "elapsed_seconds": elapsed_total,
            "checkpoint": str(output_path),
        },
    )
    print("[VAL-after] " + json.dumps(final_validation, ensure_ascii=False))
    print("[DECAY-after] " + json.dumps(metadata["final_decay"], ensure_ascii=False))
    print(f"[SAVE-final] {output_path}")


def verify(args: argparse.Namespace) -> None:
    global DECAY_W_MAX
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("experiment_name") != EXPERIMENT_NAME:
        raise AssertionError("checkpoint experiment name is not J26 2G EP1")
    state = normalized_state_dict(state_dict_from_payload(payload))
    metadata = payload.get("metadata", {})
    required = (
        "source_checkpoint_sha256",
        "source_experiment",
        "expected_source_experiment",
        "expected_corpus_sha256",
        "seq_len",
        "batch_size",
        "train_microbatch_size",
        "gradient_accumulation_steps",
        "eval_batch_size_used",
        "epochs",
        "stride",
        "total_steps",
        "corpus",
        "vocab_size",
        "vocab_sha256",
        "initial_validation",
        "final_validation",
        "completed_steps",
        "completed",
        "gpu_name",
    )
    missing = [key for key in required if key not in metadata]
    if missing:
        raise AssertionError(f"J26 metadata incomplete: {missing}")
    checks = {
        "completed": metadata["completed"] is True,
        "steps": int(metadata["completed_steps"]) == EXPECTED_TOTAL_STEPS,
        "next_batch": int(payload.get("next_batch", -1)) == EXPECTED_TOTAL_STEPS,
        "one_epoch": int(metadata["epochs"]) == 1,
        "nonoverlap_stride": int(metadata["stride"]) == int(metadata["seq_len"]),
        "microbatch_in_range": 1
        <= int(metadata["train_microbatch_size"])
        <= int(metadata["batch_size"]),
        "gradient_accumulation": int(metadata["gradient_accumulation_steps"])
        == math.ceil(
            int(metadata["batch_size"]) / int(metadata["train_microbatch_size"])
        ),
        "source_optimizer_reset": metadata.get("source_optimizer_reused") is False,
        "source_experiment": metadata["source_experiment"]
        == EXPECTED_SOURCE_EXPERIMENT,
        "expected_source_experiment": metadata["expected_source_experiment"]
        == EXPECTED_SOURCE_EXPERIMENT,
        "stage_lr": math.isclose(
            float(metadata["learning_rate"]),
            EXPECTED_STAGE_LR,
            rel_tol=0.0,
            abs_tol=1e-12,
        ),
        "corpus_bytes": int(metadata["corpus"]["bytes"]) == EXPECTED_CORPUS_BYTES,
        "corpus_characters": int(metadata["corpus"]["characters"])
        == EXPECTED_CORPUS_CHARACTERS,
        "corpus_oov": int(metadata["corpus"]["oov_characters"])
        == EXPECTED_OOV_CHARACTERS,
        "expected_corpus_sha": metadata["expected_corpus_sha256"]
        == EXPECTED_CORPUS_SHA256,
        "vocab_sha": metadata["vocab_sha256"] == EXPECTED_VOCAB_SHA256,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"J26 verification checks failed: {failed}")

    struct_table = state.get("glim_emb.struct_table")
    if struct_table is None:
        raise AssertionError("J26 state lacks GLIM structural table")
    previous_ceiling = DECAY_W_MAX
    try:
        DECAY_W_MAX = float(metadata["decay_ceiling_w"])
        model = GLIMLongContextLM(struct_table)
        incompatible = model.load_state_dict(state, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise AssertionError(str(incompatible))
    finally:
        DECAY_W_MAX = previous_ceiling

    initial = metadata["initial_validation"]
    final = metadata["final_validation"]
    metric_names = ("ce", "ppl", "bpc", "front_ce", "middle_ce", "back_ce")
    for stage_name, stage in (("initial", initial), ("final", final)):
        absent = [name for name in metric_names if name not in stage]
        if absent:
            raise AssertionError(f"{stage_name} validation missing: {absent}")
        if not all(math.isfinite(float(stage[name])) for name in metric_names):
            raise AssertionError(f"{stage_name} validation contains non-finite values")

    deltas = {
        name: float(final[name]) - float(initial[name]) for name in metric_names
    }
    report = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "experiment_name": EXPERIMENT_NAME,
        "gpu_name": metadata["gpu_name"],
        "gpu_memory_bytes": metadata.get("gpu_memory_bytes"),
        "global_batch_size": int(metadata["batch_size"]),
        "train_microbatch_size": int(metadata["train_microbatch_size"]),
        "gradient_accumulation_steps": int(
            metadata["gradient_accumulation_steps"]
        ),
        "eval_batch_size_used": int(metadata["eval_batch_size_used"]),
        "completed_steps": int(metadata["completed_steps"]),
        "total_steps": int(metadata["total_steps"]),
        "elapsed_seconds": float(metadata["elapsed_seconds"]),
        "corpus": metadata["corpus"],
        "corpus_sha256": metadata.get("corpus_sha256"),
        "source_checkpoint_sha256": metadata["source_checkpoint_sha256"],
        "vocab_sha256": metadata["vocab_sha256"],
        "initial_validation": initial,
        "final_validation": final,
        "delta_final_minus_initial": deltas,
        "run_validity_checks": checks,
        "body_signal": {
            "bpc_improved_vs_initial": deltas["bpc"] < 0.0,
            "front_ce_improved_vs_initial": deltas["front_ce"] < 0.0,
            "middle_ce_improved_vs_initial": deltas["middle_ce"] < 0.0,
            "back_ce_improved_vs_initial": deltas["back_ce"] < 0.0,
        },
        "completion_verdict": "PASS",
        "claim_boundary": metadata["claim_boundary"],
    }
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[SAVE] verification={output_path}")
    print(json.dumps(report, ensure_ascii=False))
    print("[VERIFY] J26 completion=PASS")


MOE_EXPERIMENT_NAME = "glim_moe_01_deterministic_frame_router"
MOE_ARMS = (
    "glim_structure",
    "uniform_hash",
    "shuffled_structure",
    "learned_router",
)


def route_table_from_glim(
    struct_table: torch.Tensor,
    experts: int,
    mode: str,
    seed: int,
) -> torch.Tensor:
    """Compile a no-learning token->expert table from visible GLIM frame bits."""
    vocab = int(struct_table.shape[0])
    token_ids = torch.arange(vocab, dtype=torch.int64)
    if mode == "uniform_hash":
        route = (
            token_ids * 2_654_435_761 + 1_013_904_223
        ).remainder(experts)
    else:
        bits = (struct_table.detach().cpu() > 0.5).to(torch.int64)
        cho_weights = torch.tensor(
            [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
             53, 59, 61, 67, 71, 73, 79],
            dtype=torch.int64,
        )
        jong_weights = torch.tensor(
            [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43,
             47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97],
            dtype=torch.int64,
        )
        cho_code = (bits[:, :21] * cho_weights).sum(dim=1)
        jong_code = (bits[:, 35:58] * jong_weights).sum(dim=1)
        has_batchim = (bits[:, 35:40].sum(dim=1) > 0).to(torch.int64)
        route = (
            cho_code * 3 + jong_code * 5 + has_batchim * 7
        ).remainder(experts)
        if mode == "shuffled_structure":
            generator = torch.Generator().manual_seed(seed)
            permutation = torch.randperm(vocab, generator=generator)
            shuffled = torch.empty_like(route)
            shuffled[permutation] = route
            route = shuffled
        elif mode != "glim_structure":
            raise ValueError(f"unknown fixed routing mode: {mode}")
    route[UNK_ID] = 0
    return route


class GLIMExpertAdapter(nn.Module):
    """Small residual experts; the GLIM/RWKV backbone remains frozen."""

    def __init__(
        self,
        hidden: int,
        rank: int,
        experts: int,
        route_table: torch.Tensor | None,
        learned_router: bool,
    ) -> None:
        super().__init__()
        self.expert_count = int(experts)
        self.learned_router = bool(learned_router)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden, rank, bias=False),
                    nn.GELU(),
                    nn.Linear(rank, hidden, bias=False),
                )
                for _ in range(experts)
            ]
        )
        for expert in self.experts:
            nn.init.zeros_(expert[-1].weight)
        self.router = (
            nn.Linear(hidden, experts, bias=False)
            if learned_router else None
        )
        if route_table is None:
            route_table = torch.zeros(1, dtype=torch.int64)
        self.register_buffer(
            "route_table", route_table.to(torch.int64), persistent=False
        )
        self.residual_scale = 0.25

    def forward(
        self, hidden: torch.Tensor, token_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flat = hidden.reshape(-1, hidden.shape[-1])
        if self.learned_router:
            logits = self.router(flat)
            soft = torch.softmax(logits.float(), dim=-1).to(flat.dtype)
            hard_ids = torch.argmax(soft, dim=-1)
            hard = F.one_hot(
                hard_ids, num_classes=self.expert_count
            ).to(soft.dtype)
            weights = hard + soft - soft.detach()
            expert_values = torch.stack(
                [expert(flat) for expert in self.experts], dim=1
            )
            update = torch.sum(expert_values * weights.unsqueeze(-1), dim=1)
            routes = hard_ids
        else:
            routes = self.route_table[token_ids.reshape(-1)]
            update = torch.zeros_like(flat)
            for expert_id, expert in enumerate(self.experts):
                indices = torch.nonzero(
                    routes == expert_id, as_tuple=False
                ).flatten()
                if indices.numel():
                    values = expert(flat.index_select(0, indices))
                    update = update.index_copy(0, indices, values)
        mixed = flat + self.residual_scale * update
        return mixed.view_as(hidden), routes.view_as(token_ids)


def forward_with_experts(
    model: GLIMLongContextLM,
    adapter: GLIMExpertAdapter | None,
    token_ids: torch.Tensor,
    insert_after: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    with torch.no_grad():
        hidden = model.glim_emb(token_ids)
        for index in range(insert_after + 1):
            hidden = model.blocks[index](hidden)
    routes = None
    if adapter is not None:
        hidden, routes = adapter(hidden.detach(), token_ids)
    for index in range(insert_after + 1, len(model.blocks)):
        hidden = model.blocks[index](hidden)
    return model.head(hidden), routes


def encode_probe_text(
    corpus_path: Path,
    vocab_chars: str,
    characters: int,
) -> np.ndarray:
    with corpus_path.open("r", encoding="utf-8") as handle:
        text = handle.read(characters)
    lookup = np.zeros(0x110000, dtype=np.int32)
    for token_id, char in enumerate(vocab_chars, start=1):
        lookup[ord(char)] = token_id
    codes = np.frombuffer(text.encode("utf-32-le"), dtype="<u4")
    ids = lookup[codes]
    del text, codes, lookup
    return ids


def batch_from_starts(
    ids: np.ndarray,
    starts: np.ndarray,
    offset: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    selected = starts[offset : offset + batch_size]
    windows = np.stack(
        [ids[int(start) : int(start) + seq_len + 1] for start in selected]
    )
    tensor = torch.from_numpy(windows.astype(np.int64, copy=False)).to(device)
    return tensor[:, :-1], tensor[:, 1:]


def per_window_nll(
    model: GLIMLongContextLM,
    adapter: GLIMExpertAdapter | None,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    batch_size: int,
    insert_after: int,
    device: torch.device,
) -> np.ndarray:
    values: list[np.ndarray] = []
    model.eval()
    if adapter is not None:
        adapter.eval()
    with torch.no_grad():
        for offset in range(0, len(starts), batch_size):
            x, y = batch_from_starts(
                ids, starts, offset, min(batch_size, len(starts) - offset),
                seq_len, device,
            )
            logits, _ = forward_with_experts(
                model, adapter, x, insert_after
            )
            loss = F.cross_entropy(
                logits.transpose(1, 2), y, reduction="none"
            ).mean(dim=1)
            values.append(loss.float().cpu().numpy())
    return np.concatenate(values)


def order_binding_gain_bits(
    model: GLIMLongContextLM,
    adapter: GLIMExpertAdapter | None,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    batch_size: int,
    insert_after: int,
    device: torch.device,
) -> float:
    gains = []
    prefix = seq_len * 3 // 4
    with torch.no_grad():
        for offset in range(0, len(starts), batch_size):
            x, y = batch_from_starts(
                ids, starts, offset, min(batch_size, len(starts) - offset),
                seq_len, device,
            )
            deranged = x.clone()
            deranged[:, :prefix] = torch.flip(deranged[:, :prefix], dims=(1,))
            logits_real, _ = forward_with_experts(
                model, adapter, x, insert_after
            )
            logits_bad, _ = forward_with_experts(
                model, adapter, deranged, insert_after
            )
            real = F.cross_entropy(
                logits_real[:, prefix:].transpose(1, 2),
                y[:, prefix:], reduction="none",
            ).mean(dim=1)
            bad = F.cross_entropy(
                logits_bad[:, prefix:].transpose(1, 2),
                y[:, prefix:], reduction="none",
            ).mean(dim=1)
            gains.extend(((bad - real) / math.log(2.0)).cpu().tolist())
    return float(np.mean(gains))


def paired_bootstrap_ci(
    left: np.ndarray,
    right: np.ndarray,
    seed: int,
    draws: int = 2000,
) -> dict[str, float]:
    difference = left - right
    rng = np.random.default_rng(seed)
    means = np.empty(draws, dtype=np.float64)
    for index in range(draws):
        sample = rng.integers(0, len(difference), size=len(difference))
        means[index] = float(difference[sample].mean() / math.log(2.0))
    return {
        "mean_bpc_delta": float(difference.mean() / math.log(2.0)),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
    }


def route_load(
    model: GLIMLongContextLM,
    adapter: GLIMExpertAdapter,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    batch_size: int,
    insert_after: int,
    device: torch.device,
) -> dict[str, Any]:
    counts = torch.zeros(adapter.expert_count, dtype=torch.int64)
    with torch.no_grad():
        for offset in range(0, len(starts), batch_size):
            x, _ = batch_from_starts(
                ids, starts, offset, min(batch_size, len(starts) - offset),
                seq_len, device,
            )
            _, routes = forward_with_experts(model, adapter, x, insert_after)
            counts += torch.bincount(
                routes.reshape(-1).cpu(), minlength=adapter.expert_count
            )
    fractions = counts.double() / max(1, int(counts.sum()))
    entropy = -torch.sum(
        torch.where(fractions > 0, fractions * torch.log2(fractions),
                    torch.zeros_like(fractions))
    )
    return {
        "counts": counts.tolist(),
        "fractions": fractions.tolist(),
        "max_fraction": float(fractions.max()),
        "entropy_bits": float(entropy),
        "all_experts_used": bool(torch.all(counts > 0)),
    }


def adapter_bytes(adapter: GLIMExpertAdapter) -> int:
    import io

    buffer = io.BytesIO()
    torch.save(adapter.state_dict(), buffer)
    return int(buffer.tell())


def repeat4_rate(token_ids: list[int]) -> float:
    if len(token_ids) < 4:
        return 0.0
    grams = [tuple(token_ids[i : i + 4]) for i in range(len(token_ids) - 3)]
    return 1.0 - len(set(grams)) / max(1, len(grams))


def generate_probe(
    model: GLIMLongContextLM,
    adapter: GLIMExpertAdapter | None,
    prompts: tuple[str, ...],
    vocab_chars: str,
    seq_len: int,
    new_tokens: int,
    insert_after: int,
    device: torch.device,
) -> dict[str, Any]:
    char_to_id = {char: i + 1 for i, char in enumerate(vocab_chars)}
    id_to_char = {i + 1: char for i, char in enumerate(vocab_chars)}
    rows = []
    for prompt in prompts:
        generated = [char_to_id.get(char, UNK_ID) for char in prompt]
        continuation: list[int] = []
        for _ in range(new_tokens):
            context = generated[-seq_len:]
            x = torch.tensor([context], dtype=torch.long, device=device)
            with torch.no_grad():
                logits, _ = forward_with_experts(
                    model, adapter, x, insert_after
                )
            next_id = int(torch.argmax(logits[0, -1]).item())
            generated.append(next_id)
            continuation.append(next_id)
        rows.append(
            {
                "prompt": prompt,
                "continuation": "".join(
                    id_to_char.get(token_id, "�")
                    for token_id in continuation
                ),
                "repeat4_rate": repeat4_rate(continuation),
                "unique_ratio": len(set(continuation))
                / max(1, len(continuation)),
            }
        )
    return {
        "rows": rows,
        "mean_repeat4_rate": float(np.mean([r["repeat4_rate"] for r in rows])),
        "mean_unique_ratio": float(np.mean([r["unique_ratio"] for r in rows])),
    }


def train_adapter_arm(
    model: GLIMLongContextLM,
    adapter: GLIMExpertAdapter,
    ids: np.ndarray,
    train_starts: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> list[float]:
    adapter.train()
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=args.adapter_lr, weight_decay=0.0
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda" and not torch.cuda.is_bf16_supported())
    )
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    losses = []
    for step in range(args.steps):
        offset = (step * args.batch_size) % (
            len(train_starts) - args.batch_size + 1
        )
        x, y = batch_from_starts(
            ids, train_starts, offset, args.batch_size,
            args.seq_len, device,
        )
        optimizer.zero_grad(set_to_none=True)
        context = (
            torch.autocast(device_type="cuda", dtype=amp_dtype)
            if device.type == "cuda" else nullcontext()
        )
        with context:
            logits, _ = forward_with_experts(
                model, adapter, x, args.insert_after
            )
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach()))
        if (step + 1) % args.log_every == 0:
            print(
                f"[{args.current_arm}] step={step+1}/{args.steps} "
                f"ce={np.mean(losses[-args.log_every:]):.5f}"
            )
    return losses


def run_moe_probe(args: argparse.Namespace) -> None:
    global DECAY_W_MAX
    if not torch.cuda.is_available():
        raise RuntimeError("GLIM-MoE-01 requires a Colab CUDA GPU")
    device = torch.device("cuda")
    seed_everything(args.seed)
    checkpoint_path = Path(args.checkpoint)
    corpus_path = Path(args.corpus)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not corpus_path.is_file():
        raise FileNotFoundError(corpus_path)

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = normalized_state_dict(state_dict_from_payload(payload))
    metadata = payload.get("metadata", {})
    source_experiment = payload.get("experiment_name")
    if source_experiment != EXPERIMENT_NAME:
        raise RuntimeError("source is not the completed GLIM-J26 checkpoint")
    if metadata.get("completed") is not True:
        raise RuntimeError("GLIM-J26 checkpoint is not complete")
    DECAY_W_MAX = float(metadata["decay_ceiling_w"])
    struct_table = state["glim_emb.struct_table"]
    model = GLIMLongContextLM(struct_table)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    vocab_chars = payload.get("vocab_chars") or metadata.get("vocab_chars")
    if not isinstance(vocab_chars, str) or not vocab_chars:
        raise RuntimeError("checkpoint lacks vocab_chars")
    del state, payload
    gc.collect()

    ids = encode_probe_text(corpus_path, vocab_chars, args.data_chars)
    probe_ids_sha256 = hashlib.sha256(
        ids.astype("<i4", copy=False).tobytes()
    ).hexdigest()
    split = int(len(ids) * 0.8)
    max_train = split - args.seq_len - 1
    max_val = len(ids) - args.seq_len - 1
    rng = np.random.default_rng(args.seed)
    train_starts = rng.integers(
        0, max_train, size=max(args.steps * args.batch_size, 4096),
        endpoint=False, dtype=np.int64,
    )
    val_starts = np.linspace(
        split, max_val, num=args.val_windows, dtype=np.int64
    )
    binding_starts = val_starts[: min(args.binding_windows, len(val_starts))]

    print(
        f"[GLIM-MOE-01] gpu={torch.cuda.get_device_name(0)} "
        f"chars={len(ids):,} vocab={len(vocab_chars)+1:,} "
        f"steps/arm={args.steps} seq={args.seq_len}"
    )
    baseline_nll = per_window_nll(
        model, None, ids, val_starts, args.seq_len, args.eval_batch_size,
        args.insert_after, device,
    )
    baseline_binding = order_binding_gain_bits(
        model, None, ids, binding_starts, args.seq_len,
        args.eval_batch_size, args.insert_after, device,
    )
    baseline_generation = generate_probe(
        model, None, tuple(args.prompts), vocab_chars, args.seq_len,
        args.generate_tokens, args.insert_after, device,
    )

    arm_results: dict[str, Any] = {}
    arm_nll: dict[str, np.ndarray] = {}
    for arm_index, arm in enumerate(MOE_ARMS):
        seed_everything(args.seed + 100)
        learned = arm == "learned_router"
        route_table = (
            None if learned else route_table_from_glim(
                struct_table, args.experts, arm, args.seed + 701
            )
        )
        adapter = GLIMExpertAdapter(
            HIDDEN, args.expert_rank, args.experts,
            route_table, learned_router=learned,
        ).to(device)
        args.current_arm = arm
        train_losses = train_adapter_arm(
            model, adapter, ids, train_starts, args, device
        )
        nll = per_window_nll(
            model, adapter, ids, val_starts, args.seq_len,
            args.eval_batch_size, args.insert_after, device,
        )
        binding = order_binding_gain_bits(
            model, adapter, ids, binding_starts, args.seq_len,
            args.eval_batch_size, args.insert_after, device,
        )
        generation = generate_probe(
            model, adapter, tuple(args.prompts), vocab_chars, args.seq_len,
            args.generate_tokens, args.insert_after, device,
        )
        load = route_load(
            model, adapter, ids, val_starts, args.seq_len,
            args.eval_batch_size, args.insert_after, device,
        )
        arm_nll[arm] = nll
        arm_results[arm] = {
            "validation_bpc": float(nll.mean() / math.log(2.0)),
            "validation_bpc_delta_vs_frozen": float(
                (nll.mean() - baseline_nll.mean()) / math.log(2.0)
            ),
            "train_ce_first_20": float(np.mean(train_losses[:20])),
            "train_ce_last_20": float(np.mean(train_losses[-20:])),
            "order_binding_gain_bits": binding,
            "generation": generation,
            "route_load": load,
            "trainable_parameters": int(
                sum(p.numel() for p in adapter.parameters() if p.requires_grad)
            ),
            "serialized_adapter_bytes": adapter_bytes(adapter),
        }
        print(
            f"[ARM] {arm} bpc={arm_results[arm]['validation_bpc']:.5f} "
            f"delta={arm_results[arm]['validation_bpc_delta_vs_frozen']:+.5f} "
            f"bind={binding:+.5f} repeat4="
            f"{generation['mean_repeat4_rate']:.3f}"
        )
        del adapter
        gc.collect()
        torch.cuda.empty_cache()

    comparisons = {
        control: paired_bootstrap_ci(
            arm_nll["glim_structure"], arm_nll[control],
            args.seed + 900 + index,
        )
        for index, control in enumerate(
            ("uniform_hash", "shuffled_structure", "learned_router")
        )
    }
    deterministic = arm_results["glim_structure"]
    gates = {
        "bpc_not_worse_than_frozen": (
            deterministic["validation_bpc_delta_vs_frozen"] <= 0.0
        ),
        "beats_uniform_hash_ci95": (
            comparisons["uniform_hash"]["ci95_high"] < 0.0
        ),
        "beats_shuffled_structure_ci95": (
            comparisons["shuffled_structure"]["ci95_high"] < 0.0
        ),
        "order_binding_preserved": (
            deterministic["order_binding_gain_bits"]
            >= baseline_binding - args.binding_tolerance_bits
        ),
        "generation_repeat_not_worse": (
            deterministic["generation"]["mean_repeat4_rate"]
            <= baseline_generation["mean_repeat4_rate"]
            + args.repeat_tolerance
        ),
        "all_experts_used": deterministic["route_load"]["all_experts_used"],
        "max_expert_share": (
            deterministic["route_load"]["max_fraction"]
            <= args.max_expert_fraction
        ),
        "bytes_no_more_than_learned": (
            deterministic["serialized_adapter_bytes"]
            <= arm_results["learned_router"]["serialized_adapter_bytes"]
        ),
    }
    result = {
        "experiment": MOE_EXPERIMENT_NAME,
        "verdict": (
            "GLIM_DETERMINISTIC_EXPERT_ROUTING_PASS"
            if all(gates.values())
            else "GLIM_DETERMINISTIC_EXPERT_ROUTING_FAIL"
        ),
        "question": (
            "Can visible GLIM initial/medial/final frame bits route sparse "
            "experts without a learned dispatcher and beat matched controls?"
        ),
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "source_experiment": source_experiment,
            "actual_backbone": "GLIM 58-bit frame -> frozen J26 RWKV",
            "corpus": str(corpus_path),
            "probe_prefix_characters": int(len(ids)),
            "probe_token_ids_sha256": probe_ids_sha256,
            "code_sha256": sha256_file(Path(__file__).resolve()),
        },
        "configuration": {
            "seed": args.seed,
            "experts": args.experts,
            "expert_rank": args.expert_rank,
            "insert_after_block": args.insert_after,
            "steps_per_arm": args.steps,
            "same_training_starts_all_arms": True,
            "same_expert_initialization_all_arms": True,
            "backbone_frozen": True,
            "routing_arms": list(MOE_ARMS),
        },
        "frozen_baseline": {
            "validation_bpc": float(baseline_nll.mean() / math.log(2.0)),
            "order_binding_gain_bits": baseline_binding,
            "generation": baseline_generation,
        },
        "arms": arm_results,
        "paired_glim_structure_minus_control": comparisons,
        "promotion_gates": gates,
        "claim_boundary": (
            "This is a frozen-backbone residual-adapter routing probe. "
            "It does not establish full-model MoE scaling, packed speed, "
            "energy advantage, or general semantic binding."
        ),
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[VERDICT] {result['verdict']}")
    print(f"[SAVE] {output_path}")


def moe_self_test() -> None:
    table = torch.zeros(17, STRUCT_DIM)
    table[:, 0] = torch.arange(17).remainder(2)
    table[:, 35] = torch.arange(17).remainder(3).eq(0)
    for mode in ("glim_structure", "uniform_hash", "shuffled_structure"):
        route = route_table_from_glim(table, 4, mode, 700)
        assert route.shape == (17,)
        assert int(route.min()) >= 0 and int(route.max()) < 4
    adapter = GLIMExpertAdapter(16, 4, 4, route, learned_router=False)
    hidden = torch.randn(2, 5, 16)
    ids = torch.randint(0, 17, (2, 5))
    output, routes = adapter(hidden, ids)
    assert output.shape == hidden.shape and routes.shape == ids.shape
    assert torch.equal(output, hidden)
    learned = GLIMExpertAdapter(16, 4, 4, None, learned_router=True)
    learned_output, learned_routes = learned(hidden, ids)
    assert learned_output.shape == hidden.shape
    assert learned_routes.shape == ids.shape
    tiny_model = GLIMLongContextLM(table)
    tiny_adapter = GLIMExpertAdapter(
        HIDDEN, 8, 4, route, learned_router=False
    )
    tiny_ids = torch.randint(0, 17, (2, 7))
    tiny_model.eval()
    with torch.no_grad():
        baseline_logits, _ = forward_with_experts(
            tiny_model, None, tiny_ids, insert_after=2
        )
        routed_logits, tiny_routes = forward_with_experts(
            tiny_model, tiny_adapter, tiny_ids, insert_after=2
        )
    assert baseline_logits.shape == (2, 7, 17)
    assert torch.equal(tiny_routes, route[tiny_ids])
    assert torch.equal(baseline_logits, routed_logits)
    print("[MOE-SELF-TEST] PASS")


def self_test() -> None:
    global DECAY_W_MAX
    table = torch.zeros(17, STRUCT_DIM)
    model = GLIMLongContextLM(table)
    state = model.state_dict()
    assert "glim_emb.struct_table" in state
    assert len(model.blocks) == N_LAYERS
    assert model.head.out_features == 17
    DECAY_W_MAX = -math.log(2.0) / 1792
    with torch.no_grad():
        for block in model.blocks:
            block.tm.w.fill_(0.0)
    summary = decay_summary(model)
    assert abs(summary["max_half_life"] - 1792.0) < 1.0
    starts, val_starts, split = make_windows(
        EXPECTED_CORPUS_CHARACTERS, 1792, 1024, 1043
    )
    assert split == int(EXPECTED_CORPUS_CHARACTERS * 0.9)
    assert len(starts) // 64 == EXPECTED_TOTAL_STEPS
    assert val_starts.size == 1024
    assert microbatch_candidates(64, 0)[0] == 64
    assert microbatch_candidates(64, 0)[-1] == 1
    assert microbatch_candidates(64, 24) == [24]
    print("[SELF-TEST] PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    subparsers.add_parser("moe-self-test")

    moe_parser = subparsers.add_parser("moe")
    moe_parser.add_argument(
        "--checkpoint",
        default=(
            "/content/drive/MyDrive/GLIM_J_COMP/J26/"
            "glim_j_26_j05_to_clean2g_ep1.pt"
        ),
    )
    moe_parser.add_argument(
        "--corpus", default="/content/drive/MyDrive/korean_corpus2.txt"
    )
    moe_parser.add_argument(
        "--output",
        default=(
            "/content/drive/MyDrive/GLIM_J_COMP/MOE01/"
            "glim_moe_01_results.json"
        ),
    )
    moe_parser.add_argument("--data-chars", type=int, default=20_000_000)
    moe_parser.add_argument("--seq-len", type=int, default=256)
    moe_parser.add_argument("--batch-size", type=int, default=8)
    moe_parser.add_argument("--eval-batch-size", type=int, default=8)
    moe_parser.add_argument("--val-windows", type=int, default=256)
    moe_parser.add_argument("--binding-windows", type=int, default=64)
    moe_parser.add_argument("--steps", type=int, default=200)
    moe_parser.add_argument("--experts", type=int, default=4)
    moe_parser.add_argument("--expert-rank", type=int, default=64)
    moe_parser.add_argument("--insert-after", type=int, default=2)
    moe_parser.add_argument("--adapter-lr", type=float, default=3e-4)
    moe_parser.add_argument("--log-every", type=int, default=25)
    moe_parser.add_argument("--generate-tokens", type=int, default=64)
    moe_parser.add_argument(
        "--prompts", nargs="+",
        default=["오늘 우리는", "연구의 목적은", "그 사람은"],
    )
    moe_parser.add_argument("--binding-tolerance-bits", type=float, default=0.01)
    moe_parser.add_argument("--repeat-tolerance", type=float, default=0.05)
    moe_parser.add_argument("--max-expert-fraction", type=float, default=0.60)
    moe_parser.add_argument("--seed", type=int, default=117_900)

    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument(
        "--checkpoint",
        default=(
            "/content/drive/MyDrive/GLIM_J_COMP/J26/"
            "glim_j_26_j05_to_clean2g_ep1.pt"
        ),
    )
    verify_parser.add_argument(
        "--output",
        default=(
            "/content/drive/MyDrive/GLIM_J_COMP/J26/"
            "glim_j_26_j05_to_clean2g_ep1_verification.json"
        ),
    )

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument(
        "--corpus",
        default="/content/drive/MyDrive/korean_corpus2.txt",
    )
    train_parser.add_argument(
        "--pretrained",
        default=(
            "/content/drive/MyDrive/GLIM_J_COMP/"
            "glim_j_05_longctx_1g_ep1.pt"
        ),
    )
    train_parser.add_argument(
        "--output",
        default=(
            "/content/drive/MyDrive/GLIM_J_COMP/J26/"
            "glim_j_26_j05_to_clean2g_ep1.pt"
        ),
    )
    train_parser.add_argument(
        "--latest",
        default=(
            "/content/drive/MyDrive/GLIM_J_COMP/J26/"
            "glim_j_26_j05_to_clean2g_ep1_latest.pt"
        ),
    )
    train_parser.add_argument(
        "--events",
        default=(
            "/content/drive/MyDrive/GLIM_J_COMP/J26/"
            "glim_j_26_j05_to_clean2g_ep1_events.jsonl"
        ),
    )
    train_parser.add_argument("--seq-len", type=int, default=1792)
    train_parser.add_argument("--batch-size", type=int, default=64)
    train_parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=0,
        help="0 selects the largest OOM-safe physical batch automatically",
    )
    train_parser.add_argument("--eval-batch-size", type=int, default=16)
    train_parser.add_argument("--validation-windows", type=int, default=1024)
    train_parser.add_argument("--mini-validation-windows", type=int, default=128)
    train_parser.add_argument("--mini-val-every", type=int, default=250)
    train_parser.add_argument("--lr", type=float, default=EXPECTED_STAGE_LR)
    train_parser.add_argument("--weight-decay", type=float, default=0.01)
    train_parser.add_argument("--warmup-steps", type=int, default=50)
    train_parser.add_argument("--minimum-lr-ratio", type=float, default=0.1)
    train_parser.add_argument("--max-grad-norm", type=float, default=1.0)
    train_parser.add_argument("--log-every", type=int, default=10)
    train_parser.add_argument("--save-every", type=int, default=250)
    train_parser.add_argument("--seed", type=int, default=1043)
    train_parser.add_argument("--no-resume", action="store_true")
    train_parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "self-test":
        self_test()
    elif args.command == "moe-self-test":
        moe_self_test()
    elif args.command == "moe":
        run_moe_probe(args)
    elif args.command == "verify":
        verify(args)
    else:
        train(args)


if __name__ == "__main__":
    if "ipykernel" in sys.modules:
        # Direct Colab-cell paste: mount Drive and run the locked MoE probe.
        run_moe_probe(build_parser().parse_args(["moe"]))
    else:
        main()
