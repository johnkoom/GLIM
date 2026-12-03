#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CPU-only triadic relational delta grammar audit for GLIM3-689."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_688_GLIM_RELATIONAL_DELTA_CONTEXT_AUDIT as g688


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_689_TRDG_AUDIT.json"
ALPHA = 0.5
BETA = 32.0
TARGET_FULL_BPC = 0.15


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def deltas(ids: np.ndarray, table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left = table[ids[:-1]]
    right = table[ids[1:]]
    valid = (left[:, 0] >= 0) & (right[:, 0] >= 0)
    values = np.full((len(ids) - 1, 3), -1, dtype=np.int16)
    values[valid, 0] = (right[valid, 0] - left[valid, 0]) % 19
    values[valid, 1] = (right[valid, 1] - left[valid, 1]) % 21
    values[valid, 2] = (right[valid, 2] - left[valid, 2]) % 28
    return values, valid


def sparse_fit(context: np.ndarray, target: np.ndarray, alphabet: int) -> dict[str, np.ndarray]:
    pair = context.astype(np.int64) * alphabet + target.astype(np.int64)
    pair_keys, pair_counts = np.unique(pair, return_counts=True)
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
    result = np.zeros(len(query), dtype=np.float64)
    result[found] = values[clipped[found]]
    return result


def conditional_probability(
    stats: dict[str, np.ndarray], context: np.ndarray, target: np.ndarray,
    prior: np.ndarray | float, beta: float,
) -> np.ndarray:
    alphabet = int(stats["alphabet"][0])
    query = context.astype(np.int64) * alphabet + target.astype(np.int64)
    count = lookup(stats["pair_keys"], stats["pair_counts"], query)
    total = lookup(stats["context_keys"], stats["context_counts"], context.astype(np.int64))
    return (count + beta * prior) / (total + beta)


def with_alphabet(stats: dict[str, np.ndarray], alphabet: int) -> dict[str, np.ndarray]:
    return stats | {"alphabet": np.asarray([alphabet], dtype=np.int64)}


def fit(values: np.ndarray, valid: np.ndarray) -> dict[str, Any]:
    rows = values[valid].astype(np.int64)
    dc, dj, dk = rows.T
    dc_counts = np.bincount(dc, minlength=19).astype(np.int64)
    dj_counts = np.bincount(dj, minlength=21).astype(np.int64)
    dk_counts = np.bincount(dk, minlength=28).astype(np.int64)
    global_j = with_alphabet(sparse_fit(dc, dj, 21), 21)
    global_k_context = dc * 21 + dj
    global_k = with_alphabet(sparse_fit(global_k_context, dk, 28), 28)

    current_positions = np.flatnonzero(valid)
    has_previous = current_positions >= 1
    has_previous[has_previous] &= valid[current_positions[has_previous] - 1]
    positions = current_positions[has_previous]
    previous = values[positions - 1].astype(np.int64)
    previous_code = (previous[:, 0] * 21 + previous[:, 1]) * 28 + previous[:, 2]
    current = values[positions].astype(np.int64)
    c, j, k = current.T
    previous_c = with_alphabet(sparse_fit(previous_code, c, 19), 19)
    previous_j_context = previous_code * 19 + c
    previous_j = with_alphabet(sparse_fit(previous_j_context, j, 21), 21)
    previous_k_context = (previous_j_context * 21 + j)
    previous_k = with_alphabet(sparse_fit(previous_k_context, k, 28), 28)
    return {
        "dc_counts": dc_counts,
        "dj_counts": dj_counts,
        "dk_counts": dk_counts,
        "global_j": global_j,
        "global_k": global_k,
        "previous_c": previous_c,
        "previous_j": previous_j,
        "previous_k": previous_k,
        "events": {
            "relations": int(len(rows)),
            "with_previous_relation": int(len(positions)),
            "global_j_pairs": int(len(global_j["pair_keys"])),
            "global_k_pairs": int(len(global_k["pair_keys"])),
            "previous_c_pairs": int(len(previous_c["pair_keys"])),
            "previous_j_pairs": int(len(previous_j["pair_keys"])),
            "previous_k_pairs": int(len(previous_k["pair_keys"])),
        },
    }


def score(
    values: np.ndarray, valid: np.ndarray, stats: dict[str, Any], full_tokens: int
) -> dict[str, Any]:
    positions = np.flatnonzero(valid)
    rows = values[positions].astype(np.int64)
    dc, dj, dk = rows.T
    p_dc0 = (stats["dc_counts"] + ALPHA) / (int(stats["dc_counts"].sum()) + 19 * ALPHA)
    p_dj0 = (stats["dj_counts"] + ALPHA) / (int(stats["dj_counts"].sum()) + 21 * ALPHA)
    p_dk0 = (stats["dk_counts"] + ALPHA) / (int(stats["dk_counts"].sum()) + 28 * ALPHA)
    p_c = p_dc0[dc].copy()
    p_j_prior = p_dj0[dj]
    p_j = conditional_probability(stats["global_j"], dc, dj, p_j_prior, BETA)
    global_k_context = dc * 21 + dj
    p_k_prior = p_dk0[dk]
    p_k = conditional_probability(
        stats["global_k"], global_k_context, dk, p_k_prior, BETA
    )

    has_previous = positions >= 1
    has_previous[has_previous] &= valid[positions[has_previous] - 1]
    if bool(has_previous.any()):
        selected_positions = positions[has_previous]
        previous = values[selected_positions - 1].astype(np.int64)
        previous_code = (previous[:, 0] * 21 + previous[:, 1]) * 28 + previous[:, 2]
        c = dc[has_previous]
        j = dj[has_previous]
        k = dk[has_previous]
        p_c[has_previous] = conditional_probability(
            stats["previous_c"], previous_code, c, p_c[has_previous], BETA
        )
        j_context = previous_code * 19 + c
        p_j[has_previous] = conditional_probability(
            stats["previous_j"], j_context, j, p_j[has_previous], BETA
        )
        k_context = j_context * 21 + j
        p_k[has_previous] = conditional_probability(
            stats["previous_k"], k_context, k, p_k[has_previous], BETA
        )

    probability = p_c * p_j * p_k
    if not bool(np.isfinite(probability).all()) or bool((probability <= 0).any()):
        raise RuntimeError("invalid triadic heldout probability")
    bits = -np.log2(probability)
    return {
        "relation_events": int(len(bits)),
        "relation_event_rate_full": len(bits) / full_tokens,
        "with_previous_relation": int(has_previous.sum()),
        "bits_per_relation": float(bits.mean()),
        "full_validation_bpc_contribution": float(bits.sum() / full_tokens),
    }


def arm(
    name: str, train: np.ndarray, val: np.ndarray, table: np.ndarray
) -> dict[str, Any]:
    train_values, train_valid = deltas(train, table)
    val_values, val_valid = deltas(val, table)
    stats = fit(train_values, train_valid)
    return {
        "name": name,
        "mapping_sha256": g688.sha256_array(table),
        "train": stats["events"],
        "heldout": score(val_values, val_valid, stats, len(val)),
    }


def main() -> None:
    payload = np.load(g688.CACHE, allow_pickle=True)
    train = payload["train"].astype(np.int64, copy=False)[: g688.TRAIN_LIMIT]
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    frequency = np.bincount(train, minlength=len(chars))
    true = g688.mapping(chars)
    shuffled, shuffle_audit = g688.shuffled_mapping(true, frequency)
    true_result = arm("TRUE", train, val, true)
    shuffle_result = arm("SHUFFLE", train, val, shuffled)
    true_bpc = float(true_result["heldout"]["full_validation_bpc_contribution"])
    shuffle_bpc = float(shuffle_result["heldout"]["full_validation_bpc_contribution"])
    ownership = shuffle_bpc - true_bpc
    result = {
        "experiment": "GLIM3_689_TRIADIC_RELATIONAL_DELTA_GRAMMAR_AUDIT_V1",
        "verdict": (
            "PASS_TRDG_TO_CAUSAL_MODEL"
            if ownership >= TARGET_FULL_BPC
            else "KILL_TRDG_NO_LARGE_GLIM_OWNED_GAIN"
        ),
        "cpu_only": True,
        "model_training_or_evaluation": False,
        "configuration": {
            "train_tokens": int(len(train)),
            "heldout_tokens": int(len(val)),
            "alphabets": [19, 21, 28],
            "history": "one previous full relation plus exact intra-event chain",
            "alpha": ALPHA,
            "beta": BETA,
            "target_full_bpc": TARGET_FULL_BPC,
        },
        "provenance": {
            "cache": str(g688.CACHE.resolve()),
            "cache_sha256": g688.sha256_file(g688.CACHE),
            "train_ids_sha256": g688.sha256_array(train),
            "val_ids_sha256": g688.sha256_array(val),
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
            "joint_chain_exact": True,
            "train_only_counts": True,
            "full_heldout_2m": len(val) == 2_000_000,
            "ownership_ge_0_15_bpc": ownership >= TARGET_FULL_BPC,
        },
        "claim_boundary": "Train-count triadic relation grammar audit; not a full LM score.",
    }
    atomic_json(OUT, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
