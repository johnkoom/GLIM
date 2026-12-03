#!/usr/bin/env python3
"""Raw-GLIM XNOR content address with causal successor-frame read."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM4_01_WORD_FLOW_CAUSAL_ABLATION as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_XNOR_RESONANT_SUCCESSOR_MEMORY_100K.json"
SCHEMA = "GLIM4_01_XNOR_RESONANT_SUCCESSOR_MEMORY_V1"
SEED = 40_101_513
TOP_K = 64
TEMPERATURE = 8.0
KNN_BETA = 0.25
BIGRAM_BETA = 16.0
ALPHA_GRID = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)


def bits_pm1(frames: np.ndarray) -> np.ndarray:
    shifts = np.arange(63, -1, -1, dtype=np.uint64)
    bits = ((frames[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.float32)
    return bits * 2.0 - 1.0


def event_features(ids: np.ndarray, frame_bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    previous = frame_bits[ids[:-2]]
    current = frame_bits[ids[1:-1]]
    relation = -(previous * current)
    features = np.concatenate((current, relation), axis=1).astype(np.float32)
    successors = ids[2:].astype(np.int64, copy=False)
    return features, successors


def train_bigram(train: np.ndarray, vocab: int) -> tuple[np.ndarray, np.ndarray]:
    pairs = train[:-1].astype(np.int64) * vocab + train[1:].astype(np.int64)
    counts = np.bincount(pairs, minlength=vocab * vocab).reshape(vocab, vocab)
    counts = counts.astype(np.uint32)
    unigram = np.bincount(train, minlength=vocab).astype(np.float64) + 0.5
    unigram /= unigram.sum()
    return counts, unigram


@torch.no_grad()
def memory_probabilities(
    query_ids: np.ndarray,
    frame_bits_np: np.ndarray,
    memory_features: torch.Tensor,
    memory_successors: torch.Tensor,
    unigram: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    query_features, targets = event_features(query_ids, frame_bits_np)
    output = np.empty(len(targets), dtype=np.float64)
    top_score_sum = 0.0
    exact_count = 0
    for left in range(0, len(targets), batch_size):
        right = min(left + batch_size, len(targets))
        query = torch.from_numpy(query_features[left:right]).to(device)
        similarity = query @ memory_features.T
        scores, indices = torch.topk(similarity, k=TOP_K, dim=1, largest=True, sorted=False)
        weights = torch.softmax((scores - scores.max(dim=1, keepdim=True).values) / TEMPERATURE, dim=1)
        neighbors = memory_successors[indices]
        target = torch.from_numpy(targets[left:right].copy()).to(device)
        vote = (weights * (neighbors == target[:, None]).to(weights.dtype)).sum(dim=1)
        prior = torch.from_numpy(unigram[targets[left:right]]).to(device=device, dtype=weights.dtype)
        probability = (vote + KNN_BETA * prior) / (1.0 + KNN_BETA)
        output[left:right] = probability.double().cpu().numpy()
        top_score_sum += float(scores.max(dim=1).values.sum().item())
        exact_count += int((scores.max(dim=1).values == 128.0).sum().item())
    return output, {
        "queries": len(targets),
        "mean_top_xnor_dot": top_score_sum / max(len(targets), 1),
        "exact_128_rate": exact_count / max(len(targets), 1),
    }


def bigram_probabilities(
    ids: np.ndarray, counts: np.ndarray, unigram: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    previous = ids[1:-1]
    targets = ids[2:]
    numerator = counts[previous, targets].astype(np.float64) + BIGRAM_BETA * unigram[targets]
    denominator = counts[previous].sum(axis=1).astype(np.float64) + BIGRAM_BETA
    return numerator / denominator, targets


def loss_bits(probability: np.ndarray) -> np.ndarray:
    return -np.log2(np.clip(probability, 1e-30, 1.0))


def run_arm(
    name: str,
    train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    frames: np.ndarray,
    counts: np.ndarray,
    unigram: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    print(f"[RESONANCE-{name}] build raw XNOR memory", flush=True)
    frame_bits_np = bits_pm1(frames)
    memory_np, successors_np = event_features(train, frame_bits_np)
    memory = torch.from_numpy(memory_np).to(device)
    successors = torch.from_numpy(successors_np.copy()).to(device)
    cal_memory, cal_audit = memory_probabilities(
        calibration, frame_bits_np, memory, successors, unigram, device, batch_size
    )
    cal_bigram, _ = bigram_probabilities(calibration, counts, unigram)
    grid = {}
    for alpha in ALPHA_GRID:
        mixture = (1.0 - alpha) * cal_bigram + alpha * cal_memory
        grid[str(alpha)] = float(loss_bits(mixture).mean())
    selected = min(ALPHA_GRID, key=lambda alpha: (grid[str(alpha)], alpha))
    print(f"[RESONANCE-{name}] test alpha={selected}", flush=True)
    test_memory, test_audit = memory_probabilities(
        test, frame_bits_np, memory, successors, unigram, device, batch_size
    )
    test_bigram, _ = bigram_probabilities(test, counts, unigram)
    mixed = (1.0 - selected) * test_bigram + selected * test_memory
    mixed_losses = loss_bits(mixed)
    base_losses = loss_bits(test_bigram)
    metrics = {
        "arm": name,
        "selected_alpha": selected,
        "calibration_bpc_by_alpha": grid,
        "exact_bigram_bpc": float(base_losses.mean()),
        "resonant_memory_bpc": float(loss_bits(test_memory).mean()),
        "mixture_bpc": float(mixed_losses.mean()),
        "gain_over_exact_bigram": float(base_losses.mean() - mixed_losses.mean()),
        "finite": bool(np.isfinite(mixed_losses).all()),
        "memory_events": len(memory_np),
        "calibration_audit": cal_audit,
        "test_audit": test_audit,
    }
    del memory, successors
    torch.cuda.empty_cache()
    return metrics, mixed_losses, base_losses


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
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
    chars = [str(value) for value in cache["chars"].tolist()]
    train = all_train[:100_000]
    calibration = all_train[100_000:125_000]
    test = all_val[:25_000]
    true_frames, true_audit = g712.true_frames(chars)
    frequency = np.bincount(train, minlength=len(chars))
    token_frames, token_audit = g712.permuted_frames(
        true_frames, chars, frequency, SEED + 200, False
    )
    if not token_audit["full_multiset_equal"]:
        raise RuntimeError("TOKEN control changed frame multiset")
    counts, unigram = train_bigram(train, len(chars))
    arms = {}
    losses = {}
    base_losses = None
    for name, frames in (("TRUE", true_frames), ("TOKEN", token_frames)):
        arms[name], losses[name], current_base = run_arm(
            name, train, calibration, test, frames,
            counts, unigram, device, args.batch_size,
        )
        if base_losses is None:
            base_losses = current_base
        elif not np.allclose(base_losses, current_base, atol=1e-12, rtol=0.0):
            raise RuntimeError("bigram floor changed between arms")
    base_minus_true = causal.block_ci(base_losses - losses["TRUE"])
    token_minus_true = causal.block_ci(losses["TOKEN"] - losses["TRUE"])
    gates = {
        "bigram_minus_true_ge_0_25": base_minus_true["delta_bpc"] >= 0.25,
        "bigram_minus_true_ci_positive": base_minus_true["ci95_low"] > 0.0,
        "token_minus_true_ge_0_15": token_minus_true["delta_bpc"] >= 0.15,
        "token_minus_true_ci_positive": token_minus_true["ci95_low"] > 0.0,
        "true_alpha_positive": arms["TRUE"]["selected_alpha"] > 0.0,
        "all_finite": all(row["finite"] for row in arms.values()),
        "frame_multiset_equal": bool(token_audit["full_multiset_equal"]),
    }
    verdict = (
        "PASS_XNOR_RESONANT_SUCCESSOR_MEMORY_BUILD_MODEL"
        if all(gates.values()) else "KILL_XNOR_RESONANT_SUCCESSOR_MEMORY"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "top_k": TOP_K, "temperature": TEMPERATURE,
            "knn_beta": KNN_BETA, "bigram_beta": BIGRAM_BETA,
            "alpha_grid": ALPHA_GRID,
        },
        "algorithm": {
            "key": "current GLIM64 plus previous-XOR-current GLIM64",
            "address": "raw XNOR-popcount top-k",
            "value": "causal successor GLIM64 frame",
            "learned_projection_embedding_head": False,
        },
        "arms": arms,
        "comparisons": {
            "exact_bigram_minus_true": base_minus_true,
            "token_minus_true": token_minus_true,
        },
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "cache_sha256": provenance.sha256_file(args.cache),
            "train_sha256": provenance.array_sha256(train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "true_frame_audit": true_audit,
            "token_frame_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[RESONANCE] bigram={arms['TRUE']['exact_bigram_bpc']:.6f} "
        f"true={arms['TRUE']['mixture_bpc']:.6f} "
        f"gain={base_minus_true['delta_bpc']:+.6f} "
        f"token_gap={token_minus_true['delta_bpc']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
