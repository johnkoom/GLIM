#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train-only exact order-4 PPM absolute-engine audit for GLIM3-691."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_688_GLIM_RELATIONAL_DELTA_CONTEXT_AUDIT as g688


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_691_EXACT_CONTEXT_ENGINE_AUDIT.json"
MAX_ORDER = 4
ALPHA = 0.5
BETA = 16.0
TARGET_BPC = 2.75


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def encode_context(ids: np.ndarray, order: int, vocab: int) -> np.ndarray:
    length = len(ids) - order
    result = ids[:length].astype(np.int64, copy=True)
    for offset in range(1, order):
        result *= vocab
        result += ids[offset : offset + length]
    return result


def fit_order(ids: np.ndarray, order: int, vocab: int) -> dict[str, Any]:
    context = encode_context(ids, order, vocab)
    target = ids[order:].astype(np.int64, copy=False)
    pair = context * vocab + target
    pair_keys, pair_counts = np.unique(pair, return_counts=True)
    context_keys, context_counts = np.unique(context, return_counts=True)
    return {
        "pair_keys": pair_keys,
        "pair_counts": pair_counts.astype(np.int32),
        "context_keys": context_keys,
        "context_counts": context_counts.astype(np.int32),
        "events": int(len(target)),
        "unique_pairs": int(len(pair_keys)),
        "unique_contexts": int(len(context_keys)),
    }


def lookup(keys: np.ndarray, values: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    positions = np.searchsorted(keys, query)
    clipped = np.minimum(positions, len(keys) - 1)
    found = (positions < len(keys)) & (keys[clipped] == query)
    result = np.zeros(len(query), dtype=np.float64)
    result[found] = values[clipped[found]]
    return result, found


def main() -> None:
    payload = np.load(g688.CACHE, allow_pickle=True)
    train = payload["train"].astype(np.int64, copy=False)[: g688.TRAIN_LIMIT]
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    vocab = len(chars)
    unigram = np.bincount(train, minlength=vocab).astype(np.int64)
    p0 = (unigram + ALPHA) / (int(unigram.sum()) + ALPHA * vocab)
    stats = [fit_order(train, order, vocab) for order in range(1, MAX_ORDER + 1)]

    probability = p0[val].astype(np.float64, copy=True)
    coverage: list[dict[str, Any]] = []
    for order, row in enumerate(stats, start=1):
        context = encode_context(val, order, vocab)
        target = val[order:].astype(np.int64, copy=False)
        pair_query = context * vocab + target
        pair_count, pair_seen = lookup(row["pair_keys"], row["pair_counts"], pair_query)
        context_count, context_seen = lookup(
            row["context_keys"], row["context_counts"], context
        )
        prior = probability[order:].copy()
        probability[order:] = (pair_count + BETA * prior) / (context_count + BETA)
        coverage.append({
            "order": order,
            "events": int(len(target)),
            "context_seen_rate": float(context_seen.mean()),
            "pair_seen_rate": float(pair_seen.mean()),
        })

    if not bool(np.isfinite(probability).all()) or bool((probability <= 0).any()):
        raise RuntimeError("invalid PPM probability")
    bits = -np.log2(probability)
    bpc = float(bits.mean())
    gates = {
        "train_only_counts": True,
        "train_10m": len(train) == 10_000_000,
        "full_heldout_2m": len(val) == 2_000_000,
        "finite_positive_probabilities": True,
        "heldout_bpc_le_2_75": bpc <= TARGET_BPC,
    }
    result = {
        "experiment": "GLIM3_691_EXACT_CONTEXT_ENGINE_AUDIT_V1",
        "verdict": (
            "PASS_ENGINE_TO_GLIM_RELATION_BACKOFF"
            if all(gates.values())
            else "KILL_EXACT_CONTEXT_ENGINE_NOT_TRANSFORMER_CLASS"
        ),
        "cpu_only": True,
        "model_training": False,
        "configuration": {
            "train_tokens": int(len(train)),
            "heldout_tokens": int(len(val)),
            "vocab": vocab,
            "maximum_order": MAX_ORDER,
            "alpha": ALPHA,
            "beta": BETA,
            "target_bpc": TARGET_BPC,
        },
        "provenance": {
            "cache": str(g688.CACHE.resolve()),
            "cache_sha256": g688.sha256_file(g688.CACHE),
            "train_ids_sha256": g688.sha256_array(train),
            "val_ids_sha256": g688.sha256_array(val),
        },
        "train_tables": [
            {
                key: value for key, value in row.items()
                if key in ("events", "unique_pairs", "unique_contexts")
            }
            | {"order": order}
            for order, row in enumerate(stats, start=1)
        ],
        "heldout": {
            "bpc": bpc,
            "mean_probability": float(probability.mean()),
            "coverage": coverage,
        },
        "gates": gates,
        "claim_boundary": (
            "Generic exact-context probability engine only; no GLIM ownership or Transformer comparison is claimed."
        ),
    }
    atomic_json(OUT, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
