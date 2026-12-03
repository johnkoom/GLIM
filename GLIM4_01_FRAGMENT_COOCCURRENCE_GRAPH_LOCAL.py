#!/usr/bin/env python3
"""Sparse GLIM-fragment to successor-code co-occurrence graph audit."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM4_01_PREDICTIVE_ADDRESS_ROUTER_LOCAL as router
import GLIM4_01_STRUCTURAL_INDUCTION_LEDGER_LOCAL as ledger
import GLIM4_01_WORD_FLOW_CAUSAL_ABLATION as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_FRAGMENT_COOCCURRENCE_GRAPH_100K.json"
SCHEMA = "GLIM4_01_FRAGMENT_COOCCURRENCE_GRAPH_V1"
SEED = 40_101_603
WINDOW = 64
FAMILIES = 5
BUCKETS = 4
GROUPS = FAMILIES * BUCKETS
EDGE_BETA = 8.0


def token_atoms(frames: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    fields = ledger.frame_fields(frames).astype(np.uint64)
    keys = (
        fields[:, 1],
        fields[:, 2],
        fields[:, 3],
        (fields[:, 1] << np.uint64(32)) | fields[:, 2],
        (fields[:, 2] << np.uint64(32)) | fields[:, 3],
    )
    atoms = np.empty((len(frames), FAMILIES), dtype=np.int32)
    offset = 0
    family_sizes: list[int] = []
    for family, values in enumerate(keys):
        unique, inverse = np.unique(values, return_inverse=True)
        atoms[:, family] = inverse.astype(np.int32) + offset
        family_sizes.append(len(unique))
        offset += len(unique)
    return atoms, {
        "families": ("CHO", "JUNG", "JONG", "CHO_JUNG", "JUNG_JONG"),
        "family_sizes": family_sizes,
        "total_atoms": offset,
    }


@njit
def distance_bucket(lag: int) -> int:
    if lag <= 2:
        return 0
    if lag <= 8:
        return 1
    if lag <= 24:
        return 2
    return 3


@njit
def train_graph(
    ids: np.ndarray, atoms: np.ndarray, total_atoms: int, vocab: int,
) -> tuple[np.ndarray, np.ndarray]:
    features = BUCKETS * total_atoms
    counts = np.zeros((features, vocab), dtype=np.uint32)
    totals = np.zeros(features, dtype=np.uint32)
    markers = np.zeros(features, dtype=np.int64)
    for t in range(1, len(ids)):
        epoch = t + 1
        target = int(ids[t])
        left = max(0, t - WINDOW)
        for source_position in range(left, t):
            lag = t - source_position
            bucket = distance_bucket(lag)
            source = int(ids[source_position])
            base = bucket * total_atoms
            for family in range(FAMILIES):
                feature = base + int(atoms[source, family])
                if markers[feature] != epoch:
                    markers[feature] = epoch
                    counts[feature, target] += 1
                    totals[feature] += 1
    return counts, totals


@njit
def graph_target_probabilities(
    ids: np.ndarray,
    atoms: np.ndarray,
    total_atoms: int,
    counts: np.ndarray,
    totals: np.ndarray,
    unigram: np.ndarray,
    beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    rows = len(ids) - 2
    output = np.empty((rows, GROUPS), dtype=np.float64)
    markers = np.zeros(len(totals), dtype=np.int64)
    audit = np.zeros(3, dtype=np.int64)
    for row in range(rows):
        t = row + 2
        epoch = row + 1
        target = int(ids[t])
        sums = np.zeros(GROUPS, dtype=np.float64)
        active = np.zeros(GROUPS, dtype=np.int64)
        left = max(0, t - WINDOW)
        for source_position in range(left, t):
            lag = t - source_position
            bucket = distance_bucket(lag)
            source = int(ids[source_position])
            base = bucket * total_atoms
            for family in range(FAMILIES):
                feature = base + int(atoms[source, family])
                if markers[feature] != epoch:
                    markers[feature] = epoch
                    group = bucket * FAMILIES + family
                    sums[group] += (
                        float(counts[feature, target]) + beta * unigram[target]
                    ) / (float(totals[feature]) + beta)
                    active[group] += 1
        query_groups = 0
        query_features = 0
        for group in range(GROUPS):
            if active[group] > 0:
                output[row, group] = sums[group] / active[group]
                query_groups += 1
                query_features += active[group]
            else:
                output[row, group] = unigram[target]
        audit[0] += query_groups
        audit[1] += query_features
        if query_groups > 0:
            audit[2] += 1
    return output, audit


def run_arm(
    name: str,
    train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    frames: np.ndarray,
    bigram_counts: np.ndarray,
    unigram: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    atoms, atom_audit = token_atoms(frames)
    total_atoms = int(atom_audit["total_atoms"])
    print(f"[FCG-{name}] train atoms={total_atoms}", flush=True)
    counts, totals = train_graph(train, atoms, total_atoms, len(frames))
    cal_graph, cal_audit = graph_target_probabilities(
        calibration, atoms, total_atoms, counts, totals, unigram, EDGE_BETA,
    )
    cal_bigram, _ = ledger.bigram_probabilities(calibration, bigram_counts, unigram)
    cal_experts = np.column_stack((cal_bigram, cal_graph))
    weights = router.fit_mixture(cal_experts)
    test_graph, test_audit = graph_target_probabilities(
        test, atoms, total_atoms, counts, totals, unigram, EDGE_BETA,
    )
    test_bigram, _ = ledger.bigram_probabilities(test, bigram_counts, unigram)
    test_experts = np.column_stack((test_bigram, test_graph))
    mixed = test_experts @ weights
    mixed_losses = ledger.losses(mixed)
    base_losses = ledger.losses(test_bigram)
    labels = ["BIGRAM"] + [
        f"D{bucket}_{family}"
        for bucket in range(BUCKETS)
        for family in atom_audit["families"]
    ]
    rows = max(len(test) - 2, 1)
    metrics = {
        "arm": name,
        "atom_audit": atom_audit,
        "edge_arrays_bytes": int(counts.nbytes + totals.nbytes),
        "nonzero_edges": int(np.count_nonzero(counts)),
        "weights": {label: float(weight) for label, weight in zip(labels, weights, strict=True)},
        "graph_weight": float(weights[1:].sum()),
        "calibration_bpc": float(np.mean(ledger.losses(cal_experts @ weights))),
        "exact_bigram_bpc": float(np.mean(base_losses)),
        "mixture_bpc": float(np.mean(mixed_losses)),
        "gain_over_exact_bigram": float(np.mean(base_losses - mixed_losses)),
        "finite": bool(np.isfinite(mixed_losses).all()),
        "calibration_audit": cal_audit.tolist(),
        "test_audit": {
            "mean_active_groups": float(test_audit[0] / rows),
            "mean_active_features": float(test_audit[1] / rows),
            "query_coverage": float(test_audit[2] / rows),
        },
    }
    del counts, totals, cal_graph, test_graph, cal_experts, test_experts
    gc.collect()
    return metrics, mixed_losses, base_losses


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=100_000)
    parser.add_argument("--calibration-chars", type=int, default=25_000)
    parser.add_argument("--test-chars", type=int, default=25_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    cache = np.load(args.cache, allow_pickle=True)
    all_train = cache["train"].astype(np.int64, copy=False)
    all_val = cache["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in cache["chars"].tolist()]
    train = all_train[:args.train_chars]
    calibration = all_train[args.train_chars:args.train_chars + args.calibration_chars]
    test = all_val[:args.test_chars]
    true_frames, true_audit = g712.true_frames(chars)
    frequency = np.bincount(train, minlength=len(chars))
    shuffle_frames, shuffle_audit = g712.permuted_frames(
        true_frames, chars, frequency, SEED + 100, True,
    )
    token_frames, token_audit = g712.permuted_frames(
        true_frames, chars, frequency, SEED + 200, False,
    )
    bigram_counts, unigram = ledger.train_bigram(train, len(chars))
    arms: dict[str, Any] = {}
    losses: dict[str, np.ndarray] = {}
    base_losses = None
    for name, frames in (("TRUE", true_frames), ("SHUFFLE", shuffle_frames), ("TOKEN", token_frames)):
        arms[name], losses[name], current_base = run_arm(
            name, train, calibration, test, frames, bigram_counts, unigram,
        )
        if base_losses is None:
            base_losses = current_base
        elif not np.allclose(base_losses, current_base, atol=1e-12, rtol=0.0):
            raise RuntimeError("bigram floor changed")
    assert base_losses is not None
    base_minus_true = causal.block_ci(base_losses - losses["TRUE"])
    shuffle_minus_true = causal.block_ci(losses["SHUFFLE"] - losses["TRUE"])
    token_minus_true = causal.block_ci(losses["TOKEN"] - losses["TRUE"])
    gates = {
        "base_minus_true_ge_0_15": base_minus_true["delta_bpc"] >= 0.15,
        "base_minus_true_ci_positive": base_minus_true["ci95_low"] > 0.0,
        "shuffle_minus_true_ge_0_05": shuffle_minus_true["delta_bpc"] >= 0.05,
        "shuffle_minus_true_ci_positive": shuffle_minus_true["ci95_low"] > 0.0,
        "token_minus_true_ge_0_05": token_minus_true["delta_bpc"] >= 0.05,
        "token_minus_true_ci_positive": token_minus_true["ci95_low"] > 0.0,
        "true_graph_weight_positive": arms["TRUE"]["graph_weight"] > 0.0,
        "all_finite": all(row["finite"] for row in arms.values()),
        "matched_frame_multisets": bool(
            shuffle_audit["full_multiset_equal"] and token_audit["full_multiset_equal"]
        ),
    }
    verdict = "PASS_FRAGMENT_COOCCURRENCE_GRAPH_SCALE" if all(gates.values()) else "KILL_FRAGMENT_COOCCURRENCE_GRAPH"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "configuration": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "window_characters": WINDOW,
            "distance_buckets": ("1..2", "3..8", "9..24", "25..64"),
            "source_families": FAMILIES,
            "edge_beta": EDGE_BETA,
        },
        "algorithm": {
            "source": "presence of partial GLIM fragments in the last 64 characters",
            "edge": "integer co-occurrence count to causal successor GLIM codeword",
            "router": "calibration-only scalar reliability per fragment family and distance bucket",
            "full_character_source_address": False,
            "embedding_attention_matrix_multiply": False,
        },
        "arms": arms,
        "comparisons": {
            "exact_bigram_minus_true": base_minus_true,
            "shuffle_minus_true": shuffle_minus_true,
            "token_minus_true": token_minus_true,
        },
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(ROOT / "GLIM4_01_FRAGMENT_COOCCURRENCE_GRAPH_사전설계.md"),
            "cache_sha256": provenance.sha256_file(args.cache),
            "train_sha256": provenance.array_sha256(train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "true_frame_audit": true_audit,
            "shuffle_frame_audit": shuffle_audit,
            "token_frame_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[FCG] base={arms['TRUE']['exact_bigram_bpc']:.6f} "
        f"true={arms['TRUE']['mixture_bpc']:.6f} gain={base_minus_true['delta_bpc']:+.6f} "
        f"shuffle_gap={shuffle_minus_true['delta_bpc']:+.6f} "
        f"token_gap={token_minus_true['delta_bpc']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
