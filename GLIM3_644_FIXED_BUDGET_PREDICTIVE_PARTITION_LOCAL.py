#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-644: fixed-budget deterministic predictive partition automaton."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_618_PREDICTIVE_EQUIVALENCE_AUTOMATON_LOCAL as g618


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_644_FIXED_BUDGET_PREDICTIVE_PARTITION_V1"
GAIN_GATE = 0.50
OWNERSHIP_GATE = 0.030


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[644-SAVE] {path.resolve()}", flush=True)


def grouped_predictive_features(
    ids: np.ndarray,
    index: g618.InductionIndex,
    codes: np.ndarray,
    horizons: int,
    chunk: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean future bipolar code by exact context, using bounded-memory chunks."""
    valid_rows = np.flatnonzero(index.valid)
    counts = index.counts[index.valid].astype(np.float64)
    width = int(codes.shape[1])
    features = np.empty((valid_rows.size, horizons * width), dtype=np.float32)
    for horizon in range(horizons):
        targets = ids[index.positions + horizon]
        for left in range(0, width, chunk):
            right = min(left + chunk, width)
            lane = codes[targets, left:right].astype(np.int16) * 2 - 1
            grouped = np.add.reduceat(
                lane[index.order].astype(np.int32, copy=False), index.starts, axis=0
            )[index.valid]
            features[:, horizon * width + left : horizon * width + right] = (
                grouped / counts[:, None]
            ).astype(np.float32)
    if not np.isfinite(features).all():
        raise RuntimeError("non-finite predictive features")
    return features, index.counts[index.valid].astype(np.float64)


@dataclass
class Leaf:
    indices: np.ndarray
    depth: int
    priority: float
    split_dimension: int
    variance: float


def leaf_statistics(
    features: np.ndarray, weights: np.ndarray, indices: np.ndarray, depth: int
) -> Leaf:
    if indices.size < 2:
        return Leaf(indices, depth, -math.inf, -1, 0.0)
    active = features[indices].astype(np.float64, copy=False)
    mass = weights[indices]
    total = float(mass.sum())
    mean = (active * mass[:, None]).sum(axis=0) / max(total, 1.0e-30)
    variance = (
        (active - mean[None, :]).square() * mass[:, None]
        if hasattr(active, "square")
        else ((active - mean[None, :]) ** 2) * mass[:, None]
    ).sum(axis=0) / max(total, 1.0e-30)
    dimension = int(np.argmax(variance))
    best = float(variance[dimension])
    priority = total * best if best > 1.0e-12 else -math.inf
    return Leaf(indices, depth, priority, dimension, best)


def split_leaf(
    leaf: Leaf,
    features: np.ndarray,
    weights: np.ndarray,
    context_keys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    indices = leaf.indices
    values = features[indices, leaf.split_dimension]
    order = np.lexsort((context_keys[indices], values))
    ordered = indices[order]
    cumulative = np.cumsum(weights[ordered])
    half = 0.5 * float(cumulative[-1])
    cut = int(np.searchsorted(cumulative, half, side="left")) + 1
    cut = min(max(cut, 1), ordered.size - 1)
    threshold = 0.5 * float(
        features[ordered[cut - 1], leaf.split_dimension]
        + features[ordered[cut], leaf.split_dimension]
    )
    return ordered[:cut], ordered[cut:], threshold


def fixed_budget_states(
    features: np.ndarray,
    weights: np.ndarray,
    context_keys: np.ndarray,
    budget: int,
) -> tuple[g618.StateMap, dict[str, Any]]:
    if budget < 2 or budget > features.shape[0]:
        raise ValueError("invalid state budget")
    serial = 0
    root = leaf_statistics(
        features, weights, np.arange(features.shape[0], dtype=np.int64), 0
    )
    heap: list[tuple[float, int, Leaf]] = [(-root.priority, serial, root)]
    frozen: list[Leaf] = []
    split_dimensions: list[int] = []
    thresholds: list[float] = []
    while len(heap) + len(frozen) < budget:
        if not heap:
            raise RuntimeError("predictive geometry cannot reach fixed state budget")
        _negative, _serial, leaf = heapq.heappop(heap)
        if not math.isfinite(leaf.priority):
            frozen.append(leaf)
            continue
        left, right, threshold = split_leaf(leaf, features, weights, context_keys)
        split_dimensions.append(leaf.split_dimension)
        thresholds.append(threshold)
        for child_indices in (left, right):
            child = leaf_statistics(features, weights, child_indices, leaf.depth + 1)
            serial += 1
            heapq.heappush(heap, (-child.priority, serial, child))
    leaves = frozen + [entry[2] for entry in heap]
    if len(leaves) != budget:
        raise RuntimeError("state budget mismatch")
    leaves.sort(key=lambda leaf: int(context_keys[leaf.indices].min()))
    states = np.zeros(features.shape[0], dtype=np.int32)
    for state, leaf in enumerate(leaves, 1):
        states[leaf.indices] = state
    if np.any(states == 0):
        raise RuntimeError("unassigned context state")
    state_map = g618.StateMap(
        context_keys=context_keys,
        context_states=states,
        signatures=np.arange(1, budget + 1, dtype=np.uint64),
        num_states=budget,
        valid_contexts=int(features.shape[0]),
    )
    leaf_mass = np.asarray([weights[leaf.indices].sum() for leaf in leaves], dtype=np.float64)
    audit = {
        "states": budget,
        "contexts": int(features.shape[0]),
        "feature_dimension": int(features.shape[1]),
        "max_depth": max(leaf.depth for leaf in leaves),
        "mean_depth": float(np.mean([leaf.depth for leaf in leaves])),
        "used_dimensions": int(np.unique(split_dimensions).size),
        "leaf_mass_min_mean_max": [
            float(leaf_mass.min()), float(leaf_mass.mean()), float(leaf_mass.max())
        ],
        "feature_sha256": hashlib.sha256(features.tobytes()).hexdigest(),
        "partition_sha256": hashlib.sha256(states.tobytes()).hexdigest(),
    }
    return state_map, audit


def self_test() -> dict[str, Any]:
    features = np.asarray(
        [[-2.0, 0.0], [-1.0, 0.1], [0.0, 2.0], [0.1, 1.0], [2.0, -1.0], [3.0, -2.0]],
        dtype=np.float32,
    )
    weights = np.asarray([1, 2, 3, 4, 5, 6], dtype=np.float64)
    keys = np.arange(6, dtype=np.int64)
    first, audit_a = fixed_budget_states(features, weights, keys, 4)
    second, audit_b = fixed_budget_states(features, weights, keys, 4)
    result = {
        "exact_budget": first.num_states == 4,
        "all_assigned": bool(np.all(first.context_states > 0)),
        "deterministic": bool(np.array_equal(first.context_states, second.context_states)),
        "partition_sha_equal": audit_a["partition_sha256"] == audit_b["partition_sha256"],
    }
    if not all(result.values()):
        raise RuntimeError(f"FBPP self-test failed: {result}")
    return result


def run_arm(
    name: str,
    codes: np.ndarray,
    ids: np.ndarray,
    induction: g618.InductionIndex,
    fit_start: int,
    fit_end: int,
    eval_start: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    started = time.time()
    features, support = grouped_predictive_features(
        ids, induction, codes, args.horizons
    )
    context_keys = induction.unique_keys[induction.valid]
    state_map, partition = fixed_budget_states(
        features, support, context_keys, args.state_budget
    )
    state_counts, global_counts, fit_coverage = g618.fit_state_counts(
        ids, fit_start, fit_end, args.context, args.vocab, state_map
    )
    states, targets, eval_coverage = g618.evaluation_rows(
        ids, eval_start, args.context, args.vocab, state_map
    )
    bpc, unigram = g618.flat_bpc(
        state_counts, global_counts, states, targets, args.state_alpha
    )
    result = {
        "arm": name,
        "bpc": bpc,
        "unigram_bpc": unigram,
        "gain_over_unigram": unigram - bpc,
        "fit_state_coverage": fit_coverage,
        "heldout_state_coverage": eval_coverage,
        "partition": partition,
        "elapsed_seconds": time.time() - started,
    }
    print(
        f"[644-{name}] states={args.state_budget} coverage={eval_coverage:.2%} "
        f"bpc={bpc:.5f} gain={unigram-bpc:+.5f} time={result['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return result


def run(args: argparse.Namespace) -> None:
    started = time.time()
    audit = self_test()
    text = g618.read_text(Path(args.corpus), args.max_chars)
    itos, stoi, counts = g618.make_vocab(text[: int(len(text) * 0.8)], args.vocab)
    args.vocab = len(itos)
    ids = g618.encode_ids(text, stoi)
    induction_end = int(ids.size * 0.4)
    fit_end = int(ids.size * 0.8)
    true_codes = g618.true_glim_codes(itos)
    shuffled_codes, shuffle_audit = g618.shuffled_glim_codes(
        true_codes, itos, counts, args.shuffle_seed
    )
    unicode_codes = g618.unicode_codes(itos)
    induction = g618.build_induction_index(
        ids, induction_end, args.context, args.horizons, args.vocab, args.min_support
    )
    if args.state_budget > int(induction.valid.sum()):
        raise RuntimeError("state budget exceeds valid contexts")
    print(
        f"[644-DATA] chars={ids.size:,} vocab={args.vocab} valid_contexts={int(induction.valid.sum()):,} "
        f"budget={args.state_budget}",
        flush=True,
    )
    arms = {
        name: run_arm(
            name, codes, ids, induction, induction_end, fit_end, fit_end, args
        )
        for name, codes in (
            ("TRUE_GLIM", true_codes),
            ("SHUFFLED_GLIM", shuffled_codes),
            ("UNICODE", unicode_codes),
        )
    }
    true = arms["TRUE_GLIM"]
    shuffle_gain = arms["SHUFFLED_GLIM"]["bpc"] - true["bpc"]
    unicode_gain = arms["UNICODE"]["bpc"] - true["bpc"]
    mechanism = true["gain_over_unigram"] >= GAIN_GATE
    ownership = shuffle_gain >= OWNERSHIP_GATE and unicode_gain >= OWNERSHIP_GATE
    verdict = "FBPP_PROMOTE" if mechanism and ownership else "FBPP_FAIL"
    payload = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "corpus": str(Path(args.corpus).resolve()),
            "max_chars": args.max_chars,
            "vocab": args.vocab,
            "context": args.context,
            "horizons": args.horizons,
            "min_support": args.min_support,
            "state_budget": args.state_budget,
            "state_alpha": args.state_alpha,
            "shuffle_seed": args.shuffle_seed,
            "gain_gate": GAIN_GATE,
            "ownership_gate": OWNERSHIP_GATE,
            "external_pretrained_weights_embeddings_teachers": False,
        },
        "hashes": {"code": sha256(Path(__file__))},
        "self_test": audit,
        "shuffle_audit": shuffle_audit,
        "split": {
            "induction_end": induction_end,
            "fit_end": fit_end,
            "evaluation_end": int(ids.size),
        },
        "arms": arms,
        "gains": {
            "unigram_minus_true": true["gain_over_unigram"],
            "shuffle_minus_true": shuffle_gain,
            "unicode_minus_true": unicode_gain,
        },
        "elapsed_seconds": time.time() - started,
        "claim_boundary": "Fixed-budget 2M-character automaton scout; no neural scaling or generation claim.",
    }
    save_once(Path(args.output), payload)
    print(
        f"[644-FINAL] {verdict} shuffle-true={shuffle_gain:+.5f} "
        f"unicode-true={unicode_gain:+.5f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=r"D:\COPURS_말뭉치\korean_corpus.txt")
    parser.add_argument("--max-chars", type=int, default=2_000_000)
    parser.add_argument("--vocab", type=int, default=384)
    parser.add_argument("--context", type=int, default=3)
    parser.add_argument("--horizons", type=int, default=4)
    parser.add_argument("--min-support", type=int, default=4)
    parser.add_argument("--state-budget", type=int, default=1024)
    parser.add_argument("--state-alpha", type=float, default=16.0)
    parser.add_argument("--shuffle-seed", type=int, default=618911)
    parser.add_argument("--output", default="GLIM3_644_FBPP_LOCAL.json")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.max_chars = min(args.max_chars, 150_000)
        args.vocab = min(args.vocab, 192)
        args.context = min(args.context, 2)
        args.horizons = min(args.horizons, 3)
        args.state_budget = min(args.state_budget, 128)
    run(args)


if __name__ == "__main__":
    main()
