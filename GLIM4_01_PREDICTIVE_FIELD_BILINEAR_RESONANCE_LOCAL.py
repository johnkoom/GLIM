#!/usr/bin/env python3
"""Full predictive GLIM-bit operator used as a bilinear successor metric."""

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
DEFAULT_OUTPUT = ROOT / "GLIM4_01_PREDICTIVE_FIELD_BILINEAR_RESONANCE_100K.json"
SCHEMA = "GLIM4_01_PREDICTIVE_FIELD_BILINEAR_RESONANCE_V1"
RIDGE = 1.0
PROJECTED_TEMPERATURE = 0.05
ALPHA_GRID = structural.ALPHA_GRID


def learn_operator(
    features: np.ndarray, successors: np.ndarray, frame_bits: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    x = features.astype(np.float64)
    y = frame_bits[successors].astype(np.float64)
    x_mean = x.mean(axis=0)
    y_mean = y.mean(axis=0)
    x -= x_mean
    y -= y_mean
    gram = (x.T @ x) / len(x) + RIDGE * np.eye(x.shape[1])
    cross = (x.T @ y) / len(x)
    operator = np.linalg.solve(gram, cross)
    predicted = x @ operator
    norm = np.linalg.norm(predicted, axis=1, keepdims=True)
    predicted = predicted / np.maximum(norm, 1e-12)
    residual = y - x @ operator
    audit = {
        "operator_shape": list(operator.shape),
        "operator_sha256": provenance.array_sha256(operator.astype(np.float32)),
        "train_successor_bit_rmse": float(np.sqrt(np.mean(residual * residual))),
        "mean_prediction_norm": float(norm.mean()),
        "condition_number": float(np.linalg.cond(gram)),
    }
    return operator.astype(np.float32), x_mean.astype(np.float32), predicted.astype(np.float32), audit


def projected_vote(
    scores: torch.Tensor,
    indices: torch.Tensor,
    successors: torch.Tensor,
    target: torch.Tensor,
    prior: torch.Tensor,
) -> torch.Tensor:
    weights = torch.softmax(
        (scores - scores.max(dim=1, keepdim=True).values) / PROJECTED_TEMPERATURE,
        dim=1,
    )
    vote = (weights * (successors[indices] == target[:, None]).to(weights.dtype)).sum(dim=1)
    return (vote + parent.KNN_BETA * prior) / (1.0 + parent.KNN_BETA)


@torch.no_grad()
def probabilities(
    ids: np.ndarray,
    frames: np.ndarray,
    raw_memory: torch.Tensor,
    projected_memory: torch.Tensor,
    operator: torch.Tensor,
    x_mean: torch.Tensor,
    successors: torch.Tensor,
    memory_current_frames: torch.Tensor,
    unigram: np.ndarray,
    device: torch.device,
    batch: int,
) -> tuple[np.ndarray, np.ndarray]:
    features, targets = parent.event_features(ids, parent.bits_pm1(frames))
    query_current = frames[ids[1:-1]].view(np.int64)
    exact_probability = np.empty(len(targets), dtype=np.float64)
    projected_probability = np.empty(len(targets), dtype=np.float64)
    for left in range(0, len(targets), batch):
        right = min(left + batch, len(targets))
        query = torch.from_numpy(features[left:right]).to(device)
        target = torch.from_numpy(targets[left:right].copy()).to(device)
        prior = torch.from_numpy(unigram[targets[left:right]]).to(
            device=device, dtype=query.dtype
        )
        raw_similarity = query @ raw_memory.T
        exact_scores, exact_indices = torch.topk(
            raw_similarity, k=parent.TOP_K, dim=1, sorted=False
        )
        exact_probability[left:right] = structural.vote_probability(
            exact_scores, exact_indices, successors, target, prior
        ).double().cpu().numpy()

        projected = (query - x_mean) @ operator
        projected = projected / torch.clamp(
            torch.linalg.vector_norm(projected, dim=1, keepdim=True), min=1e-12
        )
        similarity = projected @ projected_memory.T
        current = torch.from_numpy(query_current[left:right].copy()).to(device)
        similarity.masked_fill_(
            memory_current_frames[None, :] == current[:, None], float("-inf")
        )
        scores, indices = torch.topk(
            similarity, k=parent.TOP_K, dim=1, sorted=False
        )
        projected_probability[left:right] = projected_vote(
            scores, indices, successors, target, prior
        ).double().cpu().numpy()
    return exact_probability, projected_probability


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
    print(f"[PFBR-{name}] solve predictive bit operator", flush=True)
    frame_bits = parent.bits_pm1(frames)
    memory_np, successors_np = parent.event_features(train, frame_bits)
    operator_np, x_mean_np, projected_np, operator_audit = learn_operator(
        memory_np, successors_np, frame_bits
    )
    raw_memory = torch.from_numpy(memory_np).to(device)
    projected_memory = torch.from_numpy(projected_np).to(device)
    operator = torch.from_numpy(operator_np).to(device)
    x_mean = torch.from_numpy(x_mean_np).to(device)
    successors = torch.from_numpy(successors_np.copy()).to(device)
    current_frames = torch.from_numpy(
        frames[train[1:-1]].view(np.int64).copy()
    ).to(device)
    cal_exact, cal_projected = probabilities(
        calibration, frames, raw_memory, projected_memory, operator, x_mean,
        successors, current_frames, unigram, device, batch,
    )
    cal_bigram, _ = parent.bigram_probabilities(calibration, counts, unigram)
    cal_floor = (1.0 - structural.PARENT_ALPHA) * cal_bigram + structural.PARENT_ALPHA * cal_exact
    grid = {
        str(alpha): float(parent.loss_bits(
            (1.0 - alpha) * cal_floor + alpha * cal_projected
        ).mean()) for alpha in ALPHA_GRID
    }
    selected = min(ALPHA_GRID, key=lambda alpha: (grid[str(alpha)], alpha))
    print(f"[PFBR-{name}] test alpha={selected}", flush=True)
    test_exact, test_projected = probabilities(
        test, frames, raw_memory, projected_memory, operator, x_mean,
        successors, current_frames, unigram, device, batch,
    )
    test_bigram, _ = parent.bigram_probabilities(test, counts, unigram)
    floor_probability = (
        (1.0 - structural.PARENT_ALPHA) * test_bigram
        + structural.PARENT_ALPHA * test_exact
    )
    mixed_probability = (
        (1.0 - selected) * floor_probability + selected * test_projected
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
        "predictive_field_only_bpc": float(parent.loss_bits(test_projected).mean()),
        "finite": bool(np.isfinite(mixed_losses).all()),
        "operator_audit": operator_audit,
    }
    del raw_memory, projected_memory, operator, x_mean, successors, current_frames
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
        "PASS_PREDICTIVE_FIELD_BILINEAR_RESONANCE_BUILD_MODEL"
        if all(gates.values()) else "KILL_PREDICTIVE_FIELD_BILINEAR_RESONANCE"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "ridge": RIDGE, "projected_temperature": PROJECTED_TEMPERATURE,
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
            "true_frame_audit": true_audit, "token_frame_audit": token_audit,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[PFBR] floor={arms['TRUE']['exact_floor_bpc']:.6f} "
        f"true={arms['TRUE']['combined_bpc']:.6f} "
        f"gain={floor_minus_true['delta_bpc']:+.6f} "
        f"token_gap={token_minus_true['delta_bpc']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
