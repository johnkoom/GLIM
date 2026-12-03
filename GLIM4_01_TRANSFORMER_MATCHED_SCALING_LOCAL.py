#!/usr/bin/env python3
"""Matched character-level Transformer scaling control for GLIM4-01."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
LEGAL_HANGUL = 11_172
LEGAL_SPECIALS = 13
LEGAL_VOCAB = LEGAL_HANGUL + LEGAL_SPECIALS
DEFAULT_MARKERS = (100_000, 400_000, 1_000_000, 2_000_000, 4_000_000, 10_000_000, 40_000_000)
SCHEMA = "GLIM4_01_TRANSFORMER_MATCHED_SCALING_V1"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def save_json_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def is_hangul(character: str) -> bool:
    return len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3


def build_legal_map(characters: list[str]) -> tuple[np.ndarray, dict[str, Any]]:
    mapping = np.empty(len(characters), dtype=np.int64)
    special_index = 0
    legal_ids: set[int] = set()
    for source_id, character in enumerate(characters):
        if is_hangul(character):
            legal_id = ord(character) - 0xAC00
        else:
            if special_index >= LEGAL_SPECIALS:
                raise RuntimeError(f"more than {LEGAL_SPECIALS} specials")
            legal_id = LEGAL_HANGUL + special_index
            special_index += 1
        mapping[source_id] = legal_id
        legal_ids.add(legal_id)
    if special_index != LEGAL_SPECIALS or len(legal_ids) != len(characters):
        raise RuntimeError("legal alphabet map is not one-to-one")
    return mapping, {
        "source_vocab": len(characters),
        "legal_vocab": LEGAL_VOCAB,
        "hangul_in_cache": int(sum(is_hangul(value) for value in characters)),
        "specials": special_index,
        "mapping_sha256": array_sha256(mapping),
    }


class CausalSelfAttention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("width must divide heads")
        self.heads = heads
        self.head_width = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, width = x.shape
        qkv = self.qkv(x).view(batch, steps, 3, self.heads, self.head_width)
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        mixed = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        return self.proj(mixed.transpose(1, 2).contiguous().view(batch, steps, width))


class Block(nn.Module):
    def __init__(self, width: int, heads: int, expansion: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.attention = CausalSelfAttention(width, heads)
        self.ln2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, expansion, bias=False),
            nn.GELU(approximate="tanh"),
            nn.Linear(expansion, width, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class TransformerLM(nn.Module):
    def __init__(
        self, vocab: int, context: int, width: int, layers: int, heads: int, expansion: int,
    ) -> None:
        super().__init__()
        self.context = context
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(context, width)
        self.blocks = nn.ModuleList([Block(width, heads, expansion) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)
        self.head.weight = self.token.weight
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, ids: torch.Tensor, only_last: bool = False) -> torch.Tensor:
        steps = ids.shape[1]
        position = torch.arange(steps, device=ids.device)
        hidden = self.token(ids) + self.position(position)[None, :, :]
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.final_norm(hidden)
        if only_last:
            hidden = hidden[:, -1, :]
        return self.head(hidden)


def learning_rate(seen: int, total: int, peak: float, warmup: int, floor_ratio: float) -> float:
    if seen < warmup:
        return peak * max(seen, 1) / warmup
    progress = min(max((seen - warmup) / max(total - warmup, 1), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak * (floor_ratio + (1.0 - floor_ratio) * cosine)


@torch.inference_mode()
def evaluate_positions(
    model: TransformerLM,
    validation: np.ndarray,
    positions: np.ndarray,
    context: int,
    device: torch.device,
    batch_size: int,
) -> tuple[float, float]:
    model.eval()
    start_time = time.perf_counter()
    loss_sum = 0.0
    count = 0
    lengths = np.minimum(positions, context)
    for length in np.unique(lengths):
        group = positions[lengths == length]
        offsets = np.arange(int(length), 0, -1, dtype=np.int64)
        for begin in range(0, len(group), batch_size):
            current = group[begin:begin + batch_size]
            indices = current[:, None] - offsets[None, :]
            x = torch.as_tensor(validation[indices], device=device, dtype=torch.long)
            target = torch.as_tensor(validation[current], device=device, dtype=torch.long)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x, only_last=True)
            loss_sum += float(F.cross_entropy(logits.float(), target, reduction="sum").item())
            count += len(current)
    torch.cuda.synchronize(device)
    return loss_sum / count / math.log(2.0), time.perf_counter() - start_time


def checkpoint_state(model: nn.Module, config: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "config": config,
        "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
    }


def parse_markers(raw: str) -> tuple[int, ...]:
    markers = tuple(sorted({int(value.strip()) for value in raw.split(",") if value.strip()}))
    if not markers or markers[0] < 2:
        raise ValueError("markers must contain values >= 2")
    return markers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--context", type=int, choices=(2, 64), required=True)
    parser.add_argument("--markers", default=",".join(str(value) for value in DEFAULT_MARKERS))
    parser.add_argument("--validation-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1_024)
    parser.add_argument("--tokens-per-step", type=int, default=4_096)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--expansion", type=int, default=1_024)
    parser.add_argument("--peak-lr", type=float, default=3e-4)
    parser.add_argument("--warmup-targets", type=int, default=100_000)
    parser.add_argument("--lr-floor-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--skip-full-validation", action="store_true")
    args = parser.parse_args()

    if args.output.exists() or args.checkpoint.exists():
        raise FileExistsError("refusing to overwrite output/checkpoint")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    markers = parse_markers(args.markers)
    max_train = markers[-1]

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")

    load_start = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    source_train = np.asarray(payload["train"][:max_train], dtype=np.int32)
    source_validation = np.asarray(payload["val"][:args.validation_chars], dtype=np.int32)
    characters = [str(value) for value in payload["chars"].tolist()]
    if max_train > len(payload["train"]) or args.validation_chars > len(payload["val"]):
        raise ValueError("requested split exceeds cache")
    legal_map, map_audit = build_legal_map(characters)
    train = legal_map[source_train]
    validation = legal_map[source_validation]
    sample_count = min(args.sample_positions, len(validation) - 1)
    sample_positions = np.unique(
        np.linspace(1, len(validation) - 1, sample_count, dtype=np.int64)
    )
    if len(sample_positions) != sample_count:
        raise RuntimeError("sample positions are not unique")
    load_seconds = time.perf_counter() - load_start

    config = {
        "cache": str(args.cache.resolve()),
        "seed": args.seed,
        "context_characters": args.context,
        "markers": list(markers),
        "validation_chars": len(validation),
        "sample_positions": len(sample_positions),
        "sample_rule": "unique linspace positions from 1 through validation_chars-1",
        "tokens_per_step": args.tokens_per_step,
        "width": args.width,
        "layers": args.layers,
        "heads": args.heads,
        "expansion": args.expansion,
        "peak_lr": args.peak_lr,
        "warmup_targets": args.warmup_targets,
        "lr_floor_ratio": args.lr_floor_ratio,
        "weight_decay": args.weight_decay,
        "single_continuous_corpus_pass": True,
        "external_pretrained_model_weight_embedding_teacher": False,
    }
    model = TransformerLM(
        LEGAL_VOCAB, args.context, args.width, args.layers, args.heads, args.expansion,
    ).to(device)
    parameter_count = sum(value.numel() for value in model.parameters())
    parameter_bytes = sum(value.numel() * value.element_size() for value in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.peak_lr, betas=(0.9, 0.95),
        weight_decay=args.weight_decay, fused=True,
    )
    batch_size = max(1, args.tokens_per_step // args.context)
    total_targets = max_train - 1
    cursor = 0
    targets_seen = 0
    optimizer_steps = 0
    scale_results: list[dict[str, Any]] = []
    train_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)

    for marker in markers:
        stage_start = time.perf_counter()
        sequence_count = (marker - cursor - 1) // args.context
        starts = cursor + np.arange(sequence_count, dtype=np.int64) * args.context
        rng = np.random.default_rng(args.seed ^ marker)
        rng.shuffle(starts)
        stage_targets = 0
        model.train()
        offsets = np.arange(args.context + 1, dtype=np.int64)
        for begin in range(0, sequence_count, batch_size):
            batch_starts = starts[begin:begin + batch_size]
            sequences = train[batch_starts[:, None] + offsets[None, :]]
            x = torch.as_tensor(sequences[:, :-1], device=device, dtype=torch.long)
            target = torch.as_tensor(sequences[:, 1:], device=device, dtype=torch.long)
            current_targets = int(target.numel())
            targets_seen += current_targets
            stage_targets += current_targets
            lr = learning_rate(
                targets_seen, total_targets, args.peak_lr,
                args.warmup_targets, args.lr_floor_ratio,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, LEGAL_VOCAB), target.reshape(-1))
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {optimizer_steps}")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gradient_norm):
                raise RuntimeError(f"non-finite gradient at step {optimizer_steps}")
            optimizer.step()
            optimizer_steps += 1
            if optimizer_steps % 250 == 0:
                print(
                    f"[TRAIN] ctx={args.context} seed={args.seed} step={optimizer_steps} "
                    f"targets={targets_seen:,} loss={float(loss):.4f} lr={lr:.3e}",
                    flush=True,
                )
        full_end = cursor + sequence_count * args.context
        remainder = marker - full_end - 1
        if remainder > 0:
            sequence = train[full_end:marker]
            x = torch.as_tensor(sequence[:-1][None, :], device=device, dtype=torch.long)
            target = torch.as_tensor(sequence[1:][None, :], device=device, dtype=torch.long)
            current_targets = int(target.numel())
            targets_seen += current_targets
            stage_targets += current_targets
            lr = learning_rate(
                targets_seen, total_targets, args.peak_lr,
                args.warmup_targets, args.lr_floor_ratio,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, LEGAL_VOCAB), target.reshape(-1))
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite remainder loss at step {optimizer_steps}")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gradient_norm):
                raise RuntimeError(f"non-finite remainder gradient at step {optimizer_steps}")
            optimizer.step()
            optimizer_steps += 1
        cursor = marker - 1
        torch.cuda.synchronize(device)
        stage_seconds = time.perf_counter() - stage_start
        sample_bpc, eval_seconds = evaluate_positions(
            model, validation, sample_positions, args.context, device, args.eval_batch_size,
        )
        row = {
            "train_prefix_chars": marker,
            "target_exposures_cumulative": targets_seen,
            "target_exposures_stage": stage_targets,
            "optimizer_steps_cumulative": optimizer_steps,
            "sampled_validation_bpc": sample_bpc,
            "train_stage_seconds": stage_seconds,
            "sample_eval_seconds": eval_seconds,
            "stage_targets_per_second": stage_targets / max(stage_seconds, 1e-9),
            "learning_rate_end": optimizer.param_groups[0]["lr"],
        }
        scale_results.append(row)
        print(
            f"[SCALE] ctx={args.context} seed={args.seed} train={marker:,} "
            f"BPC={sample_bpc:.6f} stage={stage_seconds:.1f}s",
            flush=True,
        )

    training_seconds = time.perf_counter() - train_start
    full_bpc = None
    full_eval_seconds = None
    if not args.skip_full_validation:
        all_positions = np.arange(1, len(validation), dtype=np.int64)
        full_bpc, full_eval_seconds = evaluate_positions(
            model, validation, all_positions, args.context, device, args.eval_batch_size,
        )

    state = checkpoint_state(model, config)
    torch.save(state, args.checkpoint)
    checkpoint_bytes = args.checkpoint.stat().st_size
    checkpoint_sha = file_sha256(args.checkpoint)

    reloaded = TransformerLM(
        LEGAL_VOCAB, args.context, args.width, args.layers, args.heads, args.expansion,
    ).to(device)
    loaded = torch.load(args.checkpoint, map_location=device, weights_only=False)
    incompatible = reloaded.load_state_dict(loaded["state_dict"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict load mismatch: {incompatible}")
    reloaded_bpc, _ = evaluate_positions(
        reloaded, validation, sample_positions, args.context, device, args.eval_batch_size,
    )
    strict_error = abs(reloaded_bpc - scale_results[-1]["sampled_validation_bpc"])

    source_path = Path(__file__).resolve()
    result = {
        "schema": SCHEMA,
        "verdict": "PASS_MATCHED_TRANSFORMER_RUN",
        "configuration": config,
        "hardware": {
            "gpu": torch.cuda.get_device_name(device),
            "gpu_total_bytes": torch.cuda.get_device_properties(device).total_memory,
            "torch": torch.__version__,
            "bf16": True,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        },
        "model": {
            "architecture": "causal pre-LN Transformer, tied legal-character embedding/head",
            "parameter_count": parameter_count,
            "parameter_bytes_fp32": parameter_bytes,
            "checkpoint_bytes": checkpoint_bytes,
            "checkpoint_sha256": checkpoint_sha,
        },
        "scale": scale_results,
        "final_validation": {
            "sampled_bpc": scale_results[-1]["sampled_validation_bpc"],
            "full_bpc": full_bpc,
            "full_scored_characters": None if full_bpc is None else len(validation) - 1,
            "full_eval_seconds": full_eval_seconds,
            "strict_loaded_sampled_bpc": reloaded_bpc,
            "strict_load_error": strict_error,
        },
        "timing": {
            "load_seconds": load_seconds,
            "training_seconds": training_seconds,
            "targets_per_second_overall": targets_seen / max(training_seconds, 1e-9),
        },
        "alphabet_audit": map_audit,
        "provenance": {
            "code_sha256": file_sha256(source_path),
            "cache_sha256": file_sha256(args.cache),
            "train_prefix_sha256": array_sha256(source_train),
            "validation_sha256": array_sha256(source_validation),
            "sample_positions_sha256": array_sha256(sample_positions),
        },
        "gates": {
            "finite_scale_bpc": all(math.isfinite(row["sampled_validation_bpc"]) for row in scale_results),
            "strict_checkpoint_load": strict_error <= 1e-9,
            "same_legal_output_vocab_as_glim4_01": map_audit["legal_vocab"] == LEGAL_VOCAB,
            "single_corpus_pass": targets_seen <= max_train,
            "no_external_model": True,
        },
        "claim_boundary": "One fixed Transformer configuration; compare both seeds and both context lanes before a winner claim.",
    }
    if not all(result["gates"].values()):
        result["verdict"] = "FAIL_MATCHED_TRANSFORMER_RUN"
    save_json_once(args.output, result)
    print(
        f"[DONE] {result['verdict']} ctx={args.context} seed={args.seed} "
        f"sample={scale_results[-1]['sampled_validation_bpc']:.6f} full={full_bpc}",
        flush=True,
    )


if __name__ == "__main__":
    main()
