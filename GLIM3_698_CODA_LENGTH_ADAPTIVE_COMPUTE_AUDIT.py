#!/usr/bin/env python3
"""GLIM3-698: CPU preflight for GLIM coda-length adaptive compute."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_601_BINARY_NEXT_CONCEPT_COLAB as glim
import GLIM3_625_627_MATH_BRAIN_COMMON as common
import GLIM3_688_GLIM_RELATIONAL_DELTA_CONTEXT_AUDIT as g688
import GLIM3_691_EXACT_CONTEXT_ENGINE_AUDIT as g691


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_698_CODA_LENGTH_ADAPTIVE_COMPUTE_AUDIT.json"
TRAIN_LIMIT = 10_000_000
CAL_END = 1_000_000
TEST_END = 2_000_000
DEEP_BUDGET = 0.25
SHUFFLE_SEED = 630_078


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def bits_to_int(bits: torch.Tensor) -> int:
    value = 0
    for bit in bits.round().to(torch.int64).tolist():
        value = (value << 1) | int(bit)
    return value


def coda_groups(frames: torch.Tensor, chars: list[str]) -> np.ndarray:
    groups = np.full(len(chars), 19, dtype=np.int64)
    for token, character in enumerate(chars):
        if len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3:
            groups[token] = min(bits_to_int(frames[token, 35:40]), 18)
    return groups


def frequency_groups(chars: list[str], frequency: np.ndarray, true: np.ndarray) -> np.ndarray:
    result = np.full(len(chars), 19, dtype=np.int64)
    hangul = np.asarray(
        [
            token
            for token, character in enumerate(chars)
            if len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3
        ],
        dtype=np.int64,
    )
    group_count = len(np.unique(true[hangul]))
    ordered = hangul[np.lexsort((hangul, frequency[hangul]))]
    for group, bucket in enumerate(np.array_split(ordered, group_count)):
        result[bucket] = group
    return result


def probabilities_by_order(
    ids: np.ndarray,
    p0: np.ndarray,
    stats: list[dict[str, Any]],
    vocab: int,
) -> dict[int, np.ndarray]:
    probability = p0[ids].astype(np.float64, copy=True)
    result: dict[int, np.ndarray] = {}
    for order, row in enumerate(stats, start=1):
        context = g691.encode_context(ids, order, vocab)
        target = ids[order:].astype(np.int64, copy=False)
        pair_query = context * vocab + target
        pair_count, _ = g691.lookup(row["pair_keys"], row["pair_counts"], pair_query)
        context_count, _ = g691.lookup(
            row["context_keys"], row["context_counts"], context
        )
        prior = probability[order:].copy()
        probability[order:] = (pair_count + g691.BETA * prior) / (
            context_count + g691.BETA
        )
        result[order] = probability.copy()
    return result


def fit_fractional_group_policy(
    groups: np.ndarray, gains: np.ndarray, budget: float
) -> tuple[np.ndarray, dict[str, Any]]:
    group_count = int(groups.max()) + 1
    counts = np.bincount(groups, minlength=group_count).astype(np.float64)
    sums = np.bincount(groups, weights=gains, minlength=group_count)
    means = np.divide(sums, counts, out=np.full_like(sums, -np.inf), where=counts > 0)
    order = np.lexsort((np.arange(group_count), -means))
    fractions = np.zeros(group_count, dtype=np.float64)
    remaining = budget * len(groups)
    for group in order:
        if remaining <= 0.0 or counts[group] <= 0.0:
            continue
        used = min(counts[group], remaining)
        fractions[group] = used / counts[group]
        remaining -= used
    return fractions, {
        "cal_tokens": int(len(groups)),
        "requested_deep_fraction": float(budget),
        "cal_realized_deep_fraction": float(np.mean(fractions[groups])),
        "active_groups": int(np.count_nonzero(fractions > 0.0)),
        "fractional_groups": int(np.count_nonzero((fractions > 0.0) & (fractions < 1.0))),
    }


def evaluate_policy(
    name: str,
    group_map: np.ndarray,
    previous: np.ndarray,
    bits_shallow: np.ndarray,
    bits_deep: np.ndarray,
) -> dict[str, Any]:
    gains = bits_shallow - bits_deep
    cal = slice(4, CAL_END)
    test = slice(CAL_END, TEST_END)
    cal_groups = group_map[previous[cal]]
    test_groups = group_map[previous[test]]
    fractions, audit = fit_fractional_group_policy(
        cal_groups, gains[cal], DEEP_BUDGET
    )
    test_fraction = fractions[test_groups]
    adaptive_bits = bits_shallow[test] - test_fraction * gains[test]
    return {
        "name": name,
        "group_count": int(len(np.unique(group_map))),
        "group_map_sha256": sha256_array(group_map),
        "policy": audit,
        "test_realized_deep_fraction": float(test_fraction.mean()),
        "test_bpc": float(adaptive_bits.mean()),
        "test_gain_over_shallow": float(bits_shallow[test].mean() - adaptive_bits.mean()),
        "selected_test_gain_per_deep_token": float(
            np.sum(test_fraction * gains[test]) / np.sum(test_fraction)
        ),
        "finite": bool(np.isfinite(adaptive_bits).all()),
    }


def main() -> None:
    payload = np.load(g688.CACHE, allow_pickle=True)
    train = payload["train"].astype(np.int64, copy=False)[:TRAIN_LIMIT]
    val = payload["val"].astype(np.int64, copy=False)[:TEST_END]
    chars = [str(value) for value in payload["chars"].tolist()]
    vocab = len(chars)
    frequency = np.bincount(train, minlength=vocab).astype(np.int64)

    frames = torch.stack(
        [torch.tensor(glim.build_glim_frame(character), dtype=torch.float32) for character in chars]
    )
    char2idx = {character: token for token, character in enumerate(chars)}
    shuffled, shuffle_audit = common.matched_frame_shuffle(
        frames, char2idx, frequency, SHUFFLE_SEED
    )
    true_groups = coda_groups(frames, chars)
    shuffled_groups = coda_groups(shuffled, chars)
    token_groups = np.arange(vocab, dtype=np.int64)
    freq_groups = frequency_groups(chars, frequency, true_groups)

    unigram = np.bincount(train, minlength=vocab).astype(np.int64)
    p0 = (unigram + g691.ALPHA) / (int(unigram.sum()) + g691.ALPHA * vocab)
    stats = [g691.fit_order(train, order, vocab) for order in range(1, 5)]
    probabilities = probabilities_by_order(val, p0, stats, vocab)
    if any((~np.isfinite(value)).any() or (value <= 0.0).any() for value in probabilities.values()):
        raise RuntimeError("invalid PPM probability")
    bits_shallow = -np.log2(probabilities[1])
    bits_deep = -np.log2(probabilities[4])
    previous = np.empty_like(val)
    previous[0] = 0
    previous[1:] = val[:-1]

    maps = {
        "TRUE": true_groups,
        "SHUFFLE": shuffled_groups,
        "TOKEN": token_groups,
        "FREQ": freq_groups,
    }
    arms = {
        name: evaluate_policy(name, group_map, previous, bits_shallow, bits_deep)
        for name, group_map in maps.items()
    }
    test = slice(CAL_END, TEST_END)
    shallow_bpc = float(bits_shallow[test].mean())
    deep_bpc = float(bits_deep[test].mean())
    full_deep_gain = shallow_bpc - deep_bpc
    true_gain = arms["TRUE"]["test_gain_over_shallow"]
    ownership = {
        name: arms[name]["test_bpc"] - arms["TRUE"]["test_bpc"]
        for name in ("SHUFFLE", "TOKEN", "FREQ")
    }
    gates = {
        "train_10m_cal1m_test1m": len(train) == TRAIN_LIMIT and len(val) == TEST_END,
        "frame_row_multiset_equal": bool(shuffle_audit["row_multiset_equal"]),
        "shuffle_moved_ge_90pct": float(shuffle_audit["moved_rate_excluding_unk"]) >= 0.90,
        "all_finite": all(bool(row["finite"]) for row in arms.values()),
        "deep_fraction_near_025": all(
            abs(float(row["test_realized_deep_fraction"]) - DEEP_BUDGET) <= 0.01
            for row in arms.values()
        ),
        "retain_half_full_deep_gain": true_gain >= 0.5 * full_deep_gain,
        "beats_shuffle_ge_005": ownership["SHUFFLE"] >= 0.05,
        "beats_token_ge_005": ownership["TOKEN"] >= 0.05,
        "beats_freq_ge_005": ownership["FREQ"] >= 0.05,
    }
    verdict = (
        "OPEN_GLIM_CODA_ADAPTIVE_COMPUTE_BODY"
        if all(gates.values())
        else "KILL_GLIM_CODA_ADAPTIVE_COMPUTE_PREFLIGHT"
    )
    result = {
        "experiment": "GLIM3_698_CODA_LENGTH_ADAPTIVE_COMPUTE_AUDIT_V1",
        "verdict": verdict,
        "cpu_only": True,
        "model_training": False,
        "configuration": {
            "train_tokens": int(len(train)),
            "cal_tokens": CAL_END,
            "test_tokens": TEST_END - CAL_END,
            "shallow_order": 1,
            "deep_order": 4,
            "deep_budget": DEEP_BUDGET,
            "shuffle_seed": SHUFFLE_SEED,
        },
        "provenance": {
            "cache": str(Path(g688.CACHE).resolve()),
            "cache_sha256": g688.sha256_file(g688.CACHE),
            "train_sha256": g688.sha256_array(train),
            "val_sha256": g688.sha256_array(val),
        },
        "shuffle_audit": shuffle_audit,
        "baselines": {
            "test_shallow_bpc": shallow_bpc,
            "test_full_deep_bpc": deep_bpc,
            "test_full_deep_gain": full_deep_gain,
        },
        "arms": arms,
        "ownership_bpc": ownership,
        "true_full_deep_gain_retention": (
            true_gain / full_deep_gain if full_deep_gain > 0.0 else float("-inf")
        ),
        "gates": gates,
        "claim_boundary": (
            "Train-count PPM compute-routing proxy only. A pass opens a neural/body "
            "design; it does not itself prove a Transformer, BPC, latency, or GLIM model win."
        ),
    }
    if OUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUT}")
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": verdict,
        "baselines": result["baselines"],
        "arms": {name: {"bpc": row["test_bpc"], "gain": row["test_gain_over_shallow"]} for name, row in arms.items()},
        "ownership_bpc": ownership,
        "retention": result["true_full_deep_gain_retention"],
        "gates": gates,
    }, ensure_ascii=False, indent=2))
    print(f"[698-SAVE] {OUT}")


if __name__ == "__main__":
    main()
