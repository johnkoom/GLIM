#!/usr/bin/env python3
"""Train-only successor-supervised weights for raw GLIM XNOR retrieval."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM4_01_COUNTERFACTUAL_STRUCTURAL_RESONANCE_LOCAL as structural
import GLIM4_01_XNOR_RESONANT_SUCCESSOR_MEMORY_LOCAL as parent
import GLIM4_01_WORD_FLOW_CAUSAL_ABLATION as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_SUCCESSOR_SUPERVISED_BIT_METRIC_100K.json"
SCHEMA = "GLIM4_01_SUCCESSOR_SUPERVISED_BIT_METRIC_V1"
ALPHA_GRID = structural.ALPHA_GRID


def learn_weights(
    features: np.ndarray, successors: np.ndarray, frame_bits: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    x = features.astype(np.float64)
    y = frame_bits[successors].astype(np.float64)
    x -= x.mean(axis=0, keepdims=True)
    y -= y.mean(axis=0, keepdims=True)
    x_std = np.sqrt(np.mean(x * x, axis=0))
    y_std = np.sqrt(np.mean(y * y, axis=0))
    covariance = (x.T @ y) / len(x)
    denominator = x_std[:, None] * y_std[None, :]
    correlation = np.divide(
        covariance, denominator,
        out=np.zeros_like(covariance), where=denominator > 1e-12,
    )
    weights = np.sqrt(np.mean(correlation * correlation, axis=1))
    weights /= max(float(weights.mean()), 1e-12)
    return weights.astype(np.float32), {
        "minimum": float(weights.min()),
        "maximum": float(weights.max()),
        "mean": float(weights.mean()),
        "std": float(weights.std()),
        "top_indices": np.argsort(-weights)[:16].astype(int).tolist(),
        "weights_sha256": provenance.array_sha256(weights.astype(np.float32)),
    }


@torch.no_grad()
def probabilities(
    ids: np.ndarray,
    frames: np.ndarray,
    raw_memory: torch.Tensor,
    weighted_memory: torch.Tensor,
    sqrt_weights: torch.Tensor,
    successors: torch.Tensor,
    memory_current_frames: torch.Tensor,
    unigram: np.ndarray,
    device: torch.device,
    batch: int,
) -> tuple[np.ndarray, np.ndarray]:
    frame_bits = parent.bits_pm1(frames)
    features, targets = parent.event_features(ids, frame_bits)
    query_current = frames[ids[1:-1]].view(np.int64)
    exact_probability = np.empty(len(targets), dtype=np.float64)
    learned_probability = np.empty(len(targets), dtype=np.float64)
    for left in range(0, len(targets), batch):
        right = min(left + batch, len(targets))
        query = torch.from_numpy(features[left:right]).to(device)
        target = torch.from_numpy(targets[left:right].copy()).to(device)
        prior = torch.from_numpy(unigram[targets[left:right]]).to(
            device=device, dtype=query.dtype
        )
        raw_similarity = query @ raw_memory.T
        raw_scores, raw_indices = torch.topk(
            raw_similarity, k=parent.TOP_K, dim=1, sorted=False
        )
        exact_probability[left:right] = structural.vote_probability(
            raw_scores, raw_indices, successors, target, prior
        ).double().cpu().numpy()

        weighted_similarity = (query * sqrt_weights) @ weighted_memory.T
        current = torch.from_numpy(query_current[left:right].copy()).to(device)
        weighted_similarity.masked_fill_(
            memory_current_frames[None, :] == current[:, None], float("-inf")
        )
        learned_scores, learned_indices = torch.topk(
            weighted_similarity, k=parent.TOP_K, dim=1, sorted=False
        )
        learned_probability[left:right] = structural.vote_probability(
            learned_scores, learned_indices, successors, target, prior
        ).double().cpu().numpy()
    return exact_probability, learned_probability


def run_arm(
    name: str,
    train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    frames: np.ndarray,
    counts: np.ndarray,
    unigram: np.ndarray,
    device: torch.device,
    batch: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    print(f"[SSBM-{name}] learn successor-supervised bit metric", flush=True)
    frame_bits = parent.bits_pm1(frames)
    memory_np, successors_np = parent.event_features(train, frame_bits)
    weights, weight_audit = learn_weights(memory_np, successors_np, frame_bits)
    sqrt_weights = torch.from_numpy(np.sqrt(weights)).to(device)
    raw_memory = torch.from_numpy(memory_np).to(device)
    weighted_memory = raw_memory * sqrt_weights[None, :]
    successors = torch.from_numpy(successors_np.copy()).to(device)
    current_frames = torch.from_numpy(
        frames[train[1:-1]].view(np.int64).copy()
    ).to(device)
    cal_exact, cal_learned = probabilities(
        calibration, frames, raw_memory, weighted_memory, sqrt_weights,
        successors, current_frames, unigram, device, batch,
    )
    cal_bigram, _ = parent.bigram_probabilities(calibration, counts, unigram)
    cal_floor = (1.0 - structural.PARENT_ALPHA) * cal_bigram + structural.PARENT_ALPHA * cal_exact
    grid = {
        str(alpha): float(parent.loss_bits(
            (1.0 - alpha) * cal_floor + alpha * cal_learned
        ).mean()) for alpha in ALPHA_GRID
    }
    selected = min(ALPHA_GRID, key=lambda alpha: (grid[str(alpha)], alpha))
    print(f"[SSBM-{name}] test alpha={selected}", flush=True)
    test_exact, test_learned = probabilities(
        test, frames, raw_memory, weighted_memory, sqrt_weights,
        successors, current_frames, unigram, device, batch,
    )
    test_bigram, _ = parent.bigram_probabilities(test, counts, unigram)
    floor_probability = (
        (1.0 - structural.PARENT_ALPHA) * test_bigram
        + structural.PARENT_ALPHA * test_exact
    )
    mixed_probability = (
        (1.0 - selected) * floor_probability + selected * test_learned
    )
    floor_losses = parent.loss_bits(floor_probability)
    mixed_losses = parent.loss_bits(mixed_probability)
    metrics = {
        "arm": name,
        "selected_alpha": selected,
        "calibration_bpc_by_alpha": grid,
        "exact_floor_bpc": float(floor_losses.mean()),
        "combined_bpc": float(mixed_losses.mean()),
        "gain_over_floor": float(floor_losses.mean() - mixed_losses.mean()),
        "learned_metric_only_bpc": float(parent.loss_bits(test_learned).mean()),
        "finite": bool(np.isfinite(mixed_losses).all()),
        "weight_audit": weight_audit,
    }
    del raw_memory, weighted_memory, successors, current_frames
    torch.cuda.empty_cache()
    return metrics, mixed_losses, floor_losses


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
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
        true_frames, chars, frequency, parent.SEED + 200, False
    )
    counts, unigram = parent.train_bigram(train, len(chars))
    arms = {}
    losses = {}
    floors = {}
    for name, frames in (("TRUE", true_frames), ("TOKEN", token_frames)):
        arms[name], losses[name], floors[name] = run_arm(
            name, train, calibration, test, frames,
            counts, unigram, device, args.batch,
        )
    floor_minus_true = causal.block_ci(floors["TRUE"] - losses["TRUE"])
    token_minus_true = causal.block_ci(losses["TOKEN"] - losses["TRUE"])
    gates = {
        "floor_minus_true_ge_0_15": floor_minus_true["delta_bpc"] >= 0.15,
        "floor_minus_true_ci_positive": floor_minus_true["ci95_low"] > 0.0,
        "token_minus_true_ge_0_15": token_minus_true["delta_bpc"] >= 0.15,
        "token_minus_true_ci_positive": token_minus_true["ci95_low"] > 0.0,
        "true_alpha_positive": arms["TRUE"]["selected_alpha"] > 0.0,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_SUCCESSOR_SUPERVISED_BIT_METRIC_BUILD_MODEL"
        if all(gates.values()) else "KILL_SUCCESSOR_SUPERVISED_BIT_METRIC"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "weight_rule": "RMS successor-bit Pearson correlation normalized to mean one",
            "alpha_grid": ALPHA_GRID, "top_k": parent.TOP_K,
        },
        "arms": arms,
        "comparisons": {
            "exact_floor_minus_true": floor_minus_true,
            "token_minus_true": token_minus_true,
        },
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "cache_sha256": provenance.sha256_file(args.cache),
            "true_frame_audit": true_audit,
            "token_frame_audit": token_audit,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[SSBM] floor={arms['TRUE']['exact_floor_bpc']:.6f} "
        f"true={arms['TRUE']['combined_bpc']:.6f} "
        f"gain={floor_minus_true['delta_bpc']:+.6f} "
        f"token_gap={token_minus_true['delta_bpc']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
