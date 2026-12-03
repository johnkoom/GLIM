#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CPU-only compressibility audit for GLIM3-688 GRDC."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
OUT = ROOT / "GLIM3_688_GRDC_CONTEXT_AUDIT.json"
TRAIN_LIMIT = 10_000_000
M = 19 * 21 * 28
BETA = 32.0
ALPHA = 0.5
SHUFFLE_SEED = 688_701
TARGET_FULL_BPC = 0.15


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def mapping(chars: list[str]) -> np.ndarray:
    result = np.full((len(chars), 3), -1, dtype=np.int16)
    for token, character in enumerate(chars):
        if len(character) == 1 and "가" <= character <= "힣":
            value = ord(character) - 0xAC00
            result[token] = (value // 588, (value % 588) // 28, value % 28)
    return result


def shuffled_mapping(
    true: np.ndarray, frequency: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    output = true.copy()
    hangul = np.flatnonzero(true[:, 0] >= 0)
    order = np.asarray(
        sorted(hangul.tolist(), key=lambda token: (int(frequency[token]), token)),
        dtype=np.int64,
    )
    bins = np.array_split(order, 8)
    rng = np.random.default_rng(SHUFFLE_SEED)
    moved = 0
    for ids in bins:
        rng.shuffle(ids)
        donors = np.roll(ids, 1)
        output[ids] = true[donors]
        moved += int(np.count_nonzero(ids != donors))
    different = int(np.count_nonzero(np.any(output[hangul] != true[hangul], axis=1)))
    if moved != len(hangul) or different != len(hangul):
        raise RuntimeError("shuffle is not a complete derangement")
    true_rows = true[hangul]
    shuffled_rows = output[hangul]
    true_order = np.lexsort((true_rows[:, 2], true_rows[:, 1], true_rows[:, 0]))
    shuffled_order = np.lexsort(
        (shuffled_rows[:, 2], shuffled_rows[:, 1], shuffled_rows[:, 0])
    )
    return output, {
        "hangul_rows": int(len(hangul)),
        "frequency_quantile_bin_sizes": [int(len(ids)) for ids in bins],
        "moved_rows": moved,
        "different_rows": different,
        "true_sha256": sha256_array(true),
        "shuffle_sha256": sha256_array(output),
        "tuple_multiset_preserved": bool(
            np.array_equal(true_rows[true_order], shuffled_rows[shuffled_order])
        ),
    }


def relations(ids: np.ndarray, table: np.ndarray) -> np.ndarray:
    left = table[ids[:-1]]
    right = table[ids[1:]]
    valid = (left[:, 0] >= 0) & (right[:, 0] >= 0)
    result = np.full(len(ids) - 1, -1, dtype=np.int32)
    dc = (right[valid, 0].astype(np.int32) - left[valid, 0].astype(np.int32)) % 19
    dj = (right[valid, 1].astype(np.int32) - left[valid, 1].astype(np.int32)) % 21
    dk = (right[valid, 2].astype(np.int32) - left[valid, 2].astype(np.int32)) % 28
    result[valid] = (dc * 21 + dj) * 28 + dk
    return result


def sparse_counts(context: np.ndarray, target: np.ndarray) -> dict[str, np.ndarray]:
    pair_key = context.astype(np.int64) * M + target.astype(np.int64)
    pair_keys, pair_counts = np.unique(pair_key, return_counts=True)
    context_keys, context_counts = np.unique(context.astype(np.int64), return_counts=True)
    return {
        "pair_keys": pair_keys,
        "pair_counts": pair_counts.astype(np.int64),
        "context_keys": context_keys,
        "context_counts": context_counts.astype(np.int64),
    }


def lookup(keys: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    positions = np.searchsorted(keys, query)
    clipped = np.minimum(positions, len(keys) - 1)
    found = (positions < len(keys)) & (keys[clipped] == query)
    output = np.zeros(len(query), dtype=np.float64)
    output[found] = values[clipped[found]]
    return output


def fit(rel: np.ndarray) -> dict[str, Any]:
    valid = rel >= 0
    unigram = np.bincount(rel[valid], minlength=M).astype(np.int64)
    valid1 = valid[1:] & valid[:-1]
    one = sparse_counts(rel[:-1][valid1], rel[1:][valid1])
    valid2 = valid[2:] & valid[1:-1] & valid[:-2]
    context2 = rel[:-2][valid2].astype(np.int64) * M + rel[1:-1][valid2]
    two = sparse_counts(context2, rel[2:][valid2])
    return {
        "unigram": unigram,
        "one": one,
        "two": two,
        "events": {
            "unigram": int(valid.sum()),
            "order1": int(valid1.sum()),
            "order2": int(valid2.sum()),
            "order1_pairs": int(len(one["pair_keys"])),
            "order2_pairs": int(len(two["pair_keys"])),
        },
    }


def score(rel: np.ndarray, stats: dict[str, Any], full_tokens: int) -> dict[str, Any]:
    valid = rel >= 0
    indices = np.flatnonzero(valid)
    target = rel[indices].astype(np.int64)
    unigram = stats["unigram"]
    p0_table = (unigram + ALPHA) / (int(unigram.sum()) + ALPHA * M)
    probability = p0_table[target].copy()
    depth = np.zeros(len(indices), dtype=np.int8)

    use1 = indices >= 1
    use1[use1] &= rel[indices[use1] - 1] >= 0
    if bool(use1.any()):
        positions = indices[use1]
        previous = rel[positions - 1].astype(np.int64)
        current = rel[positions].astype(np.int64)
        query = previous * M + current
        count = lookup(stats["one"]["pair_keys"], stats["one"]["pair_counts"], query)
        total = lookup(
            stats["one"]["context_keys"], stats["one"]["context_counts"], previous
        )
        probability[use1] = (count + BETA * p0_table[current]) / (total + BETA)
        depth[use1] = 1

    use2 = indices >= 2
    use2[use2] &= (rel[indices[use2] - 1] >= 0) & (rel[indices[use2] - 2] >= 0)
    if bool(use2.any()):
        positions = indices[use2]
        previous2 = rel[positions - 2].astype(np.int64)
        previous1 = rel[positions - 1].astype(np.int64)
        current = rel[positions].astype(np.int64)
        context = previous2 * M + previous1
        query = context * M + current
        count = lookup(stats["two"]["pair_keys"], stats["two"]["pair_counts"], query)
        total = lookup(
            stats["two"]["context_keys"], stats["two"]["context_counts"], context
        )
        prior = probability[use2]
        probability[use2] = (count + BETA * prior) / (total + BETA)
        depth[use2] = 2

    if not bool(np.isfinite(probability).all()) or bool((probability <= 0).any()):
        raise RuntimeError("invalid heldout probability")
    bits = -np.log2(probability)
    return {
        "relation_events": int(len(bits)),
        "relation_event_rate_full": len(bits) / full_tokens,
        "bits_per_relation": float(bits.mean()),
        "full_validation_bpc_contribution": float(bits.sum() / full_tokens),
        "depth0_events": int(np.count_nonzero(depth == 0)),
        "depth1_events": int(np.count_nonzero(depth == 1)),
        "depth2_events": int(np.count_nonzero(depth == 2)),
    }


def arm(name: str, train: np.ndarray, val: np.ndarray, table: np.ndarray) -> dict[str, Any]:
    train_rel = relations(train, table)
    val_rel = relations(val, table)
    stats = fit(train_rel)
    result = {
        "name": name,
        "mapping_sha256": sha256_array(table),
        "train": stats["events"],
        "heldout": score(val_rel, stats, len(val)),
    }
    return result


def main() -> None:
    payload = np.load(CACHE, allow_pickle=True)
    train = payload["train"].astype(np.int64, copy=False)[:TRAIN_LIMIT]
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    frequency = np.bincount(train, minlength=len(chars))
    true = mapping(chars)
    shuffled, shuffle_audit = shuffled_mapping(true, frequency)
    true_result = arm("TRUE", train, val, true)
    shuffle_result = arm("SHUFFLE", train, val, shuffled)
    true_bpc = float(true_result["heldout"]["full_validation_bpc_contribution"])
    shuffle_bpc = float(shuffle_result["heldout"]["full_validation_bpc_contribution"])
    ownership = shuffle_bpc - true_bpc
    result = {
        "experiment": "GLIM3_688_GRDC_CONTEXT_AUDIT_V1",
        "verdict": (
            "PASS_GRDC_TO_CAUSAL_MODEL"
            if ownership >= TARGET_FULL_BPC
            else "KILL_GRDC_NO_LARGE_RELATIONAL_COMPRESSIBILITY"
        ),
        "cpu_only": True,
        "model_training_or_evaluation": False,
        "configuration": {
            "train_tokens": int(len(train)),
            "heldout_tokens": int(len(val)),
            "relation_alphabet": M,
            "maximum_relation_context_order": 2,
            "alpha": ALPHA,
            "beta": BETA,
            "target_full_bpc": TARGET_FULL_BPC,
        },
        "provenance": {
            "cache": str(CACHE.resolve()),
            "cache_sha256": sha256_file(CACHE),
            "train_ids_sha256": sha256_array(train),
            "val_ids_sha256": sha256_array(val),
        },
        "shuffle_audit": shuffle_audit,
        "true": true_result,
        "shuffle": shuffle_result,
        "ownership": {
            "shuffle_minus_true_full_bpc": ownership,
            "target_full_bpc": TARGET_FULL_BPC,
        },
        "gates": {
            "mapping_rows_deranged": shuffle_audit["different_rows"] == shuffle_audit["hangul_rows"],
            "same_relation_alphabet": True,
            "train_only_counts": True,
            "full_heldout_2m": len(val) == 2_000_000,
            "ownership_ge_0_15_bpc": ownership >= TARGET_FULL_BPC,
        },
        "claim_boundary": (
            "Fixed-order train-count relation compressibility only; not an achieved full LM BPC."
        ),
    }
    atomic_json(OUT, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
