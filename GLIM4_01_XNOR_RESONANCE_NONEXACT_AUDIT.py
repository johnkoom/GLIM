#!/usr/bin/env python3
"""Diagnose canonical ownership only on queries without exact pair matches."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM4_01_XNOR_RESONANT_SUCCESSOR_MEMORY_LOCAL as resonance
import GLIM4_01_WORD_FLOW_CAUSAL_ABLATION as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM4_01_XNOR_RESONANCE_NONEXACT_100K.json"
SCHEMA = "GLIM4_01_XNOR_RESONANCE_NONEXACT_V1"
ALPHA = 0.5


@torch.no_grad()
def query(
    ids: np.ndarray,
    frames: np.ndarray,
    memory: torch.Tensor,
    successors: torch.Tensor,
    unigram: np.ndarray,
    device: torch.device,
    batch: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    frame_bits = resonance.bits_pm1(frames)
    features, targets = resonance.event_features(ids, frame_bits)
    probability = np.empty(len(targets), dtype=np.float64)
    exact = np.zeros(len(targets), dtype=bool)
    for left in range(0, len(targets), batch):
        right = min(left + batch, len(targets))
        q = torch.from_numpy(features[left:right]).to(device)
        similarity = q @ memory.T
        scores, indices = torch.topk(similarity, k=resonance.TOP_K, dim=1, sorted=False)
        weights = torch.softmax(
            (scores - scores.max(dim=1, keepdim=True).values) / resonance.TEMPERATURE,
            dim=1,
        )
        target = torch.from_numpy(targets[left:right].copy()).to(device)
        vote = (weights * (successors[indices] == target[:, None]).to(weights.dtype)).sum(dim=1)
        prior = torch.from_numpy(unigram[targets[left:right]]).to(device=device, dtype=weights.dtype)
        p = (vote + resonance.KNN_BETA * prior) / (1.0 + resonance.KNN_BETA)
        probability[left:right] = p.double().cpu().numpy()
        exact[left:right] = (scores.max(dim=1).values == 128.0).cpu().numpy()
    return probability, exact


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    device = torch.device("cuda:0")
    cache = np.load(ROOT / "glim_61_corpus_cache_50m.npz", allow_pickle=True)
    train = cache["train"].astype(np.int64, copy=False)[:100_000]
    test = cache["val"].astype(np.int64, copy=False)[:25_000]
    chars = [str(value) for value in cache["chars"].tolist()]
    true_frames, _ = g712.true_frames(chars)
    frequency = np.bincount(train, minlength=len(chars))
    token_frames, token_audit = g712.permuted_frames(
        true_frames, chars, frequency, resonance.SEED + 200, False
    )
    counts, unigram = resonance.train_bigram(train, len(chars))
    bigram, _ = resonance.bigram_probabilities(test, counts, unigram)
    rows = {}
    losses = {}
    exact_mask = None
    for name, frames in (("TRUE", true_frames), ("TOKEN", token_frames)):
        features, successors_np = resonance.event_features(train, resonance.bits_pm1(frames))
        memory = torch.from_numpy(features).to(device)
        successors = torch.from_numpy(successors_np.copy()).to(device)
        p, exact = query(test, frames, memory, successors, unigram, device)
        mixed = (1.0 - ALPHA) * bigram + ALPHA * p
        loss = resonance.loss_bits(mixed)
        losses[name] = loss
        rows[name] = {
            "full_bpc": float(loss.mean()),
            "exact_bpc": float(loss[exact].mean()),
            "nonexact_bpc": float(loss[~exact].mean()),
            "exact_rate": float(exact.mean()),
            "nonexact_events": int((~exact).sum()),
        }
        if exact_mask is None:
            exact_mask = exact
        elif not np.array_equal(exact_mask, exact):
            raise RuntimeError("exact-pair mask changed under frame permutation")
        del memory, successors
        torch.cuda.empty_cache()
    nonexact_gap = causal.block_ci(
        (losses["TOKEN"] - losses["TRUE"])[~exact_mask]
    )
    result = {
        "schema": SCHEMA,
        "verdict": (
            "NONEXACT_CANONICAL_SIGNAL" if nonexact_gap["ci95_low"] > 0.0
            else "NO_NONEXACT_CANONICAL_SIGNAL"
        ),
        "alpha_fixed_from_parent_calibration": ALPHA,
        "arms": rows,
        "nonexact_token_minus_true": nonexact_gap,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "parent_code_sha256": provenance.sha256_file(Path(resonance.__file__)),
            "cache_sha256": provenance.sha256_file(ROOT / "glim_61_corpus_cache_50m.npz"),
            "token_audit": token_audit,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[NONEXACT] true={rows['TRUE']['nonexact_bpc']:.6f} "
        f"token={rows['TOKEN']['nonexact_bpc']:.6f} "
        f"gap={nonexact_gap['delta_bpc']:+.6f} "
        f"CI=[{nonexact_gap['ci95_low']:+.6f},{nonexact_gap['ci95_high']:+.6f}]",
        flush=True,
    )
    print(f"[VERDICT] {result['verdict']}", flush=True)


if __name__ == "__main__":
    main()
