#!/usr/bin/env python3
"""Exact successor memory plus cross-frame GLIM structural resonance branch."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM4_01_XNOR_RESONANT_SUCCESSOR_MEMORY_LOCAL as parent
import GLIM4_01_WORD_FLOW_CAUSAL_ABLATION as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_COUNTERFACTUAL_STRUCTURAL_RESONANCE_100K.json"
SCHEMA = "GLIM4_01_COUNTERFACTUAL_STRUCTURAL_RESONANCE_V1"
PARENT_ALPHA = 0.5
ALPHA_GRID = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)


def vote_probability(
    scores: torch.Tensor,
    indices: torch.Tensor,
    successors: torch.Tensor,
    target: torch.Tensor,
    prior: torch.Tensor,
) -> torch.Tensor:
    weights = torch.softmax(
        (scores - scores.max(dim=1, keepdim=True).values) / parent.TEMPERATURE,
        dim=1,
    )
    vote = (weights * (successors[indices] == target[:, None]).to(weights.dtype)).sum(dim=1)
    return (vote + parent.KNN_BETA * prior) / (1.0 + parent.KNN_BETA)


@torch.no_grad()
def probabilities(
    ids: np.ndarray,
    frames: np.ndarray,
    memory: torch.Tensor,
    successors: torch.Tensor,
    memory_current_frames: torch.Tensor,
    unigram: np.ndarray,
    device: torch.device,
    batch: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    frame_bits = parent.bits_pm1(frames)
    features, targets = parent.event_features(ids, frame_bits)
    query_current = frames[ids[1:-1]].view(np.int64)
    exact_probability = np.empty(len(targets), dtype=np.float64)
    structural_probability = np.empty(len(targets), dtype=np.float64)
    excluded_sum = 0
    for left in range(0, len(targets), batch):
        right = min(left + batch, len(targets))
        query = torch.from_numpy(features[left:right]).to(device)
        similarity = query @ memory.T
        target = torch.from_numpy(targets[left:right].copy()).to(device)
        prior = torch.from_numpy(unigram[targets[left:right]]).to(
            device=device, dtype=similarity.dtype
        )
        exact_scores, exact_indices = torch.topk(
            similarity, k=parent.TOP_K, dim=1, sorted=False
        )
        exact_probability[left:right] = vote_probability(
            exact_scores, exact_indices, successors, target, prior
        ).double().cpu().numpy()

        current = torch.from_numpy(query_current[left:right].copy()).to(device)
        excluded = memory_current_frames[None, :] == current[:, None]
        excluded_sum += int(excluded.sum().item())
        similarity.masked_fill_(excluded, float("-inf"))
        structural_scores, structural_indices = torch.topk(
            similarity, k=parent.TOP_K, dim=1, sorted=False
        )
        structural_probability[left:right] = vote_probability(
            structural_scores, structural_indices, successors, target, prior
        ).double().cpu().numpy()
    return exact_probability, structural_probability, {
        "queries": len(targets),
        "mean_excluded_same_frame_events": excluded_sum / max(len(targets), 1),
    }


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
    print(f"[STRUCT-{name}] build exact and cross-frame memories", flush=True)
    memory_np, successors_np = parent.event_features(train, parent.bits_pm1(frames))
    memory = torch.from_numpy(memory_np).to(device)
    successors = torch.from_numpy(successors_np.copy()).to(device)
    current_frames_np = frames[train[1:-1]].view(np.int64)
    memory_current_frames = torch.from_numpy(current_frames_np.copy()).to(device)

    cal_exact, cal_struct, cal_audit = probabilities(
        calibration, frames, memory, successors, memory_current_frames,
        unigram, device, batch,
    )
    cal_bigram, _ = parent.bigram_probabilities(calibration, counts, unigram)
    cal_floor = (1.0 - PARENT_ALPHA) * cal_bigram + PARENT_ALPHA * cal_exact
    grid = {
        str(alpha): float(parent.loss_bits(
            (1.0 - alpha) * cal_floor + alpha * cal_struct
        ).mean())
        for alpha in ALPHA_GRID
    }
    selected = min(ALPHA_GRID, key=lambda alpha: (grid[str(alpha)], alpha))
    print(f"[STRUCT-{name}] test alpha={selected}", flush=True)
    test_exact, test_struct, test_audit = probabilities(
        test, frames, memory, successors, memory_current_frames,
        unigram, device, batch,
    )
    test_bigram, _ = parent.bigram_probabilities(test, counts, unigram)
    floor_probability = (1.0 - PARENT_ALPHA) * test_bigram + PARENT_ALPHA * test_exact
    mixed_probability = (
        (1.0 - selected) * floor_probability + selected * test_struct
    )
    floor_losses = parent.loss_bits(floor_probability)
    mixed_losses = parent.loss_bits(mixed_probability)
    metrics = {
        "arm": name,
        "selected_structural_alpha": selected,
        "calibration_bpc_by_alpha": grid,
        "exact_floor_bpc": float(floor_losses.mean()),
        "combined_bpc": float(mixed_losses.mean()),
        "gain_over_exact_floor": float(floor_losses.mean() - mixed_losses.mean()),
        "structural_only_bpc": float(parent.loss_bits(test_struct).mean()),
        "finite": bool(np.isfinite(mixed_losses).all()),
        "calibration_audit": cal_audit,
        "test_audit": test_audit,
    }
    del memory, successors, memory_current_frames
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
    floor_losses = None
    for name, frames in (("TRUE", true_frames), ("TOKEN", token_frames)):
        arms[name], losses[name], current_floor = run_arm(
            name, train, calibration, test, frames,
            counts, unigram, device, args.batch,
        )
        if floor_losses is None:
            floor_losses = current_floor
    floor_minus_true = causal.block_ci(floor_losses - losses["TRUE"])
    token_minus_true = causal.block_ci(losses["TOKEN"] - losses["TRUE"])
    gates = {
        "floor_minus_true_ge_0_15": floor_minus_true["delta_bpc"] >= 0.15,
        "floor_minus_true_ci_positive": floor_minus_true["ci95_low"] > 0.0,
        "token_minus_true_ge_0_15": token_minus_true["delta_bpc"] >= 0.15,
        "token_minus_true_ci_positive": token_minus_true["ci95_low"] > 0.0,
        "true_alpha_positive": arms["TRUE"]["selected_structural_alpha"] > 0.0,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_COUNTERFACTUAL_STRUCTURAL_RESONANCE_BUILD_MODEL"
        if all(gates.values()) else "KILL_COUNTERFACTUAL_STRUCTURAL_RESONANCE"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "parent_alpha": PARENT_ALPHA, "structural_alpha_grid": ALPHA_GRID,
            "top_k": parent.TOP_K, "temperature": parent.TEMPERATURE,
        },
        "algorithm": {
            "floor": "fixed exact bigram plus exact-pair XNOR successor memory",
            "structural_branch": "exclude every identical current GLIM64 frame then XNOR-read successors",
            "learned_projection_embedding_head": False,
        },
        "arms": arms,
        "comparisons": {
            "exact_floor_minus_true": floor_minus_true,
            "token_minus_true": token_minus_true,
        },
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "parent_code_sha256": provenance.sha256_file(Path(parent.__file__)),
            "cache_sha256": provenance.sha256_file(args.cache),
            "true_frame_audit": true_audit,
            "token_frame_audit": token_audit,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[STRUCT] floor={arms['TRUE']['exact_floor_bpc']:.6f} "
        f"true={arms['TRUE']['combined_bpc']:.6f} "
        f"gain={floor_minus_true['delta_bpc']:+.6f} "
        f"token_gap={token_minus_true['delta_bpc']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
