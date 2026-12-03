#!/usr/bin/env python3
"""Frozen GLIM-field residual over an exact-frame bigram floor."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM4_01_TO_02_GLIM_FIELD_CONV_LOCAL as field
import GLIM4_01_WORD_FLOW_CAUSAL_ABLATION as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_TRUE = ROOT / "GLIM4_01_TO_02_GLIM_FIELD_CONV_TRUE_100K.pt"
DEFAULT_TOKEN = ROOT / "GLIM4_01_TO_02_GLIM_FIELD_CONV_TOKEN_100K.pt"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_TO_02_FIELD_MEMORY_RESIDUAL_100K.json"
SCHEMA = "GLIM4_01_TO_02_FIELD_MEMORY_RESIDUAL_V1"
ALPHA_GRID = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)
SEED = 40_102_004


def train_bigram(train: np.ndarray, vocab: int) -> tuple[np.ndarray, np.ndarray]:
    pairs = train[:-1].astype(np.int64) * vocab + train[1:].astype(np.int64)
    counts = np.bincount(pairs, minlength=vocab * vocab).reshape(vocab, vocab)
    counts = counts.astype(np.uint32)
    unigram = np.bincount(train, minlength=vocab).astype(np.float64) + 0.5
    unigram /= unigram.sum()
    return counts, unigram


def chunks(ids: torch.Tensor, chunk: int):
    context = 127
    for left in range(0, len(ids) - 1, chunk):
        right = min(left + chunk, len(ids) - 1)
        source_left = max(0, left - context)
        source = ids[source_left:right]
        select_left = left - source_left
        select_right = right - source_left
        yield left, right, source, select_left, select_right


@torch.no_grad()
def score(
    model: field.GlimFieldConv,
    ids: torch.Tensor,
    frame_bits: torch.Tensor,
    counts: np.ndarray,
    unigram: np.ndarray,
    alphas: tuple[float, ...],
    chunk_size: int,
) -> dict[float, np.ndarray]:
    model.eval()
    losses = {alpha: np.empty(len(ids) - 1, dtype=np.float64) for alpha in alphas}
    for left, right, source, select_left, select_right in chunks(ids, chunk_size):
        bit_logits = model(frame_bits[source].unsqueeze(0))[0, select_left:select_right]
        field_logits = bit_logits @ frame_bits.T
        previous = ids[left:right].cpu().numpy()
        targets = ids[left + 1 : right + 1]
        target_np = targets.cpu().numpy()
        raw = counts[previous].astype(np.float64)
        totals = raw.sum(axis=1)
        probability = (
            raw + field.BIGRAM_BETA * unigram[None, :]
        ) / (totals[:, None] + field.BIGRAM_BETA)
        memory_logits = torch.from_numpy(np.log(np.clip(probability, 1e-30, 1.0))).to(
            device=ids.device, dtype=field_logits.dtype
        )
        for alpha in alphas:
            combined = memory_logits + alpha * field_logits
            batch_loss = F.cross_entropy(combined, targets, reduction="none")
            losses[alpha][left:right] = (batch_loss / math.log(2.0)).cpu().numpy()
    return losses


def load_arm(path: Path, device: torch.device) -> tuple[field.GlimFieldConv, torch.Tensor, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    channels = int(checkpoint["config"]["channels"])
    model = field.GlimFieldConv(channels).to(device)
    incompatible = model.load_state_dict(checkpoint["model_state"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict load failed: {incompatible}")
    bits = torch.from_numpy(field.frame_bits(checkpoint["frames"])).to(device)
    return model, bits, checkpoint


def run_arm(
    name: str,
    checkpoint_path: Path,
    calibration: np.ndarray,
    test: np.ndarray,
    counts: np.ndarray,
    unigram: np.ndarray,
    device: torch.device,
    chunk_size: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    print(f"[FIELD-MEM-{name}] strict-load and calibrate", flush=True)
    model, bits, checkpoint = load_arm(checkpoint_path, device)
    cal_ids = torch.from_numpy(calibration.copy()).to(device)
    cal_losses = score(
        model, cal_ids, bits, counts, unigram, ALPHA_GRID, chunk_size
    )
    grid = {str(alpha): float(cal_losses[alpha].mean()) for alpha in ALPHA_GRID}
    selected = min(ALPHA_GRID, key=lambda alpha: (grid[str(alpha)], alpha))
    print(f"[FIELD-MEM-{name}] test alpha={selected}", flush=True)
    test_ids = torch.from_numpy(test.copy()).to(device)
    test_losses = score(
        model, test_ids, bits, counts, unigram, (0.0, selected), chunk_size
    )
    metrics = {
        "arm": name,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": provenance.sha256_file(checkpoint_path),
        "checkpoint_arm": checkpoint["arm"],
        "selected_alpha": selected,
        "calibration_bpc_by_alpha": grid,
        "exact_memory_bpc": float(test_losses[0.0].mean()),
        "combined_bpc": float(test_losses[selected].mean()),
        "gain_over_exact_memory": float(
            test_losses[0.0].mean() - test_losses[selected].mean()
        ),
        "finite": bool(np.isfinite(test_losses[selected]).all()),
    }
    return metrics, test_losses[selected], test_losses[0.0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--true-checkpoint", type=Path, default=DEFAULT_TRUE)
    parser.add_argument("--token-checkpoint", type=Path, default=DEFAULT_TOKEN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--chunk-size", type=int, default=2048)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    device = torch.device(args.device)
    started = time.perf_counter()
    cache = np.load(args.cache, allow_pickle=True)
    all_train = cache["train"].astype(np.int64, copy=False)
    all_val = cache["val"].astype(np.int64, copy=False)
    train = all_train[:100_000]
    calibration = all_train[100_000:125_000]
    test = all_val[:25_000]
    counts, unigram = train_bigram(train, len(cache["chars"]))
    arms = {}
    losses = {}
    base_losses = None
    for name, path in (("TRUE", args.true_checkpoint), ("TOKEN", args.token_checkpoint)):
        arms[name], losses[name], current_base = run_arm(
            name, path, calibration, test, counts, unigram, device, args.chunk_size
        )
        if base_losses is None:
            base_losses = current_base
        elif not np.allclose(base_losses, current_base, atol=1e-7, rtol=0.0):
            raise RuntimeError("exact-memory floor changed between arms")
    memory_minus_true = causal.block_ci(base_losses - losses["TRUE"])
    token_minus_true = causal.block_ci(losses["TOKEN"] - losses["TRUE"])
    gates = {
        "memory_minus_true_ge_0_25": memory_minus_true["delta_bpc"] >= 0.25,
        "memory_minus_true_ci_positive": memory_minus_true["ci95_low"] > 0.0,
        "token_minus_true_ge_0_15": token_minus_true["delta_bpc"] >= 0.15,
        "token_minus_true_ci_positive": token_minus_true["ci95_low"] > 0.0,
        "true_alpha_positive": arms["TRUE"]["selected_alpha"] > 0.0,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_FIELD_MEMORY_RESIDUAL_PROMOTE_GLIM4_02"
        if all(gates.values()) else "KILL_GLIM_FIELD_CONV_FAMILY"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {
            "cache": str(args.cache), "true_checkpoint": str(args.true_checkpoint),
            "token_checkpoint": str(args.token_checkpoint), "output": str(args.output),
            "alpha_grid": ALPHA_GRID,
        },
        "arms": arms,
        "comparisons": {
            "exact_memory_minus_true": memory_minus_true,
            "token_minus_true": token_minus_true,
        },
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "cache_sha256": provenance.sha256_file(args.cache),
            "train_sha256": provenance.array_sha256(train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[FIELD-MEM] memory={arms['TRUE']['exact_memory_bpc']:.6f} "
        f"true={arms['TRUE']['combined_bpc']:.6f} "
        f"gain={memory_minus_true['delta_bpc']:+.6f} "
        f"token_gap={token_minus_true['delta_bpc']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
