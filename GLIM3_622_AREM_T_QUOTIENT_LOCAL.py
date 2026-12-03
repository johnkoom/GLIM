#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 622: local five-arm scout of GLIM-AREM.

The registered GLIM-specific question is narrow: after an exact n-gram memory
has already been added to frozen GLIM3-101, does a target-free jongseong
quotient backoff beat both the exact-memory arm and a frequency-matched
component shuffle?

This is a 5M-memory / small-heldout scout.  It makes no 2G, BPC-1.5,
generation-quality, or transformer-beating claim.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import GLIM3_601_BINARY_NEXT_CONCEPT_COLAB as glim
import GLIM3_611_HIPPOCAMPAL_EXACT_CHUNK_MEMORY_LOCAL as exact
import GLIM3_612_HIPPOCAMPAL_101_HYBRID_ARENA_LOCAL as arena


CODE_VERSION = "GLIM3_622_AREM_T_QUOTIENT_5ARM_LOCAL_V1"
SEED = 622_101
MEMORY_TRAIN_END = 5_000_000
CAL_START = 40_000_000
CAL_END = 45_000_000
TEST_START = 45_000_000
TEST_END = 50_000_000
MAX_ORDER = 5
COMPONENT_CONTEXT_LENGTHS = (1, 2)
ALPHA = 0.1

LINEAR_WEIGHTS = tuple(float(x) for x in np.linspace(0.0, 1.0, 11))
LOG_WEIGHTS = tuple(float(x) for x in np.linspace(0.0, 1.0, 11))
HIER_WEIGHTS = (0.2, 0.4, 0.6, 0.8)
QUOTIENT_SCALES = (0.0, 0.25, 0.5, 0.75, 1.0)
KAPPAS = (1.0, 4.0, 16.0)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def configure_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("GLIM3 622 requires the local CUDA device")
    device = torch.device("cuda")
    glim.DEVICE = device
    glim.USE_AMP = True
    glim.USE_SCALER = False
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    return device


def read_prefix(corpus: Path, required: int) -> str:
    with corpus.open("r", encoding="utf-8", errors="ignore") as handle:
        text = handle.read(required)
    if len(text) < required:
        raise RuntimeError(f"corpus too short: {len(text):,} < {required:,}")
    return text


def encode(text: str, char2idx: dict[str, int]) -> np.ndarray:
    return np.fromiter(
        (char2idx.get(character, 0) for character in text),
        dtype=np.uint64,
        count=len(text),
    )


def make_starts(begin: int, end: int, windows: int, seq_len: int, salt: int) -> np.ndarray:
    rng = np.random.default_rng(SEED + salt)
    return np.sort(
        rng.integers(
            begin + MAX_ORDER,
            end - seq_len - 2,
            size=windows,
            dtype=np.int64,
        )
    )


def make_sequences(
    text: str,
    char2idx: dict[str, int],
    starts: np.ndarray,
    seq_len: int,
) -> tuple[np.ndarray, int]:
    prefix = MAX_ORDER - 1
    rows = [
        encode(text[int(start) - prefix : int(start) + seq_len + 1], char2idx)
        for start in starts
    ]
    return np.stack(rows), prefix


def build_unigram(model: dict, vocab: int) -> np.ndarray:
    counts = np.zeros(vocab, dtype=np.float64)
    counts[model["unique"].astype(np.int64)] = model["counts"]
    probability = (counts + ALPHA) / (float(model["total"]) + ALPHA * vocab)
    return probability.astype(np.float32)


def prepare_exact_table(model: dict, vocab: int) -> dict:
    types = model["types"].astype(np.int64, copy=False)
    starts = np.empty(len(types), dtype=np.int64)
    if len(starts):
        starts[0] = 0
        if len(starts) > 1:
            np.cumsum(types[:-1], out=starts[1:])
    return {
        "contexts": model["contexts"],
        "totals": model["totals"],
        "types": model["types"],
        "starts": starts,
        "successors": (model["unique"] % np.uint64(vocab)).astype(np.int32),
        "counts": model["counts"],
        "bytes": int(
            model["contexts"].nbytes
            + model["totals"].nbytes
            + model["types"].nbytes
            + starts.nbytes
            + model["unique"].nbytes
            + model["counts"].nbytes
        ),
    }


def context_codes(values: np.ndarray, length: int, base: int) -> np.ndarray:
    width = len(values) - length
    code = np.zeros(width, dtype=np.uint64)
    radix = np.uint64(base)
    for offset in range(length):
        code *= radix
        code += values[offset : offset + width]
    return code


def build_conditional_table(
    train_ids: np.ndarray,
    component_map: np.ndarray,
    length: int,
    component_base: int,
    vocab: int,
) -> dict:
    projected = component_map[train_ids.astype(np.int64)]
    contexts = context_codes(projected, length, component_base)
    targets = train_ids[length:]
    pair = contexts * np.uint64(vocab) + targets
    del projected, contexts, targets
    unique, counts = np.unique(pair, return_counts=True)
    del pair
    counts = counts.astype(np.uint32, copy=False)
    row_context = unique // np.uint64(vocab)
    context_unique, starts, types = np.unique(
        row_context, return_index=True, return_counts=True
    )
    totals = np.add.reduceat(counts.astype(np.uint64), starts)
    successors = (unique % np.uint64(vocab)).astype(np.int32)
    result = {
        "contexts": context_unique,
        "totals": totals,
        "types": types.astype(np.uint32, copy=False),
        "starts": starts.astype(np.int64, copy=False),
        "successors": successors,
        "counts": counts,
    }
    result["bytes"] = int(sum(value.nbytes for value in result.values() if hasattr(value, "nbytes")))
    del unique, row_context
    gc.collect()
    return result


def make_jong_maps(
    char2idx: dict[str, int],
    vocab: int,
    train_frequency: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, dict]:
    true_map = np.arange(vocab, dtype=np.uint64) + np.uint64(28)
    hangul_ids: list[int] = []
    for character, token_id in char2idx.items():
        if len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3:
            offset = ord(character) - 0xAC00
            true_map[token_id] = np.uint64(offset % 28)
            hangul_ids.append(int(token_id))
    component_base = 28 + vocab
    shuffled = true_map.copy()
    ordered = np.asarray(
        sorted(hangul_ids, key=lambda token_id: (train_frequency[token_id], token_id)),
        dtype=np.int64,
    )
    rng = np.random.default_rng(SEED + 77)
    bin_sizes = []
    for bucket in np.array_split(ordered, 8):
        bucket = bucket.copy()
        if len(bucket) <= 1:
            continue
        rng.shuffle(bucket)
        donors = np.roll(bucket, 1)
        shuffled[bucket] = true_map[donors]
        bin_sizes.append(int(len(bucket)))
    active = np.asarray(hangul_ids, dtype=np.int64)
    moved = float(np.mean(shuffled[active] != true_map[active])) if len(active) else 0.0
    audit = {
        "hangul_vocab_rows": int(len(active)),
        "frequency_bins": bin_sizes,
        "component_value_moved_rate": moved,
        "true_component_histogram": np.bincount(true_map[active].astype(np.int64), minlength=28).tolist(),
        "shuffle_component_histogram": np.bincount(shuffled[active].astype(np.int64), minlength=28).tolist(),
    }
    if audit["true_component_histogram"] != audit["shuffle_component_histogram"]:
        raise AssertionError("shuffle did not preserve the jongseong multiset")
    return true_map, shuffled, component_base, audit


def hangul_frame_audit(model, char2idx: dict[str, int]) -> dict:
    rows = model.frame_table.detach().float().cpu().numpy()
    packed: list[bytes] = []
    for character, token_id in char2idx.items():
        if len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3:
            packed.append(np.packbits(rows[token_id] > 0).tobytes())
    unique = len(set(packed))
    return {
        "hangul_rows": len(packed),
        "unique_packed_rows": unique,
        "collisions": len(packed) - unique,
        "exact_full_address_is_token_id_isomorphism": len(packed) == unique,
    }


def batch_context_codes(
    sequences: np.ndarray,
    prefix: int,
    seq_len: int,
    length: int,
    base: int,
    component_map: np.ndarray | None = None,
) -> np.ndarray:
    target_indices = np.arange(prefix + 1, prefix + seq_len + 1)
    code = np.zeros((len(sequences), seq_len), dtype=np.uint64)
    radix = np.uint64(base)
    for offset in range(length):
        values = sequences[:, target_indices - length + offset]
        if component_map is not None:
            values = component_map[values.astype(np.int64)]
        code *= radix
        code += values
    return code.reshape(-1)


def apply_witten_bell(
    probability: np.ndarray,
    table: dict,
    keys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    positions = np.searchsorted(table["contexts"], keys)
    valid = positions < len(table["contexts"])
    clipped = np.minimum(positions, max(len(table["contexts"]) - 1, 0))
    hit = valid & (table["contexts"][clipped] == keys)
    totals_per_row = np.zeros(len(keys), dtype=np.float32)
    if not np.any(hit):
        return probability, totals_per_row
    hit_rows = np.flatnonzero(hit)
    hit_positions = clipped[hit_rows]
    for table_position in np.unique(hit_positions):
        rows = hit_rows[hit_positions == table_position]
        total = float(table["totals"][table_position])
        types = int(table["types"][table_position])
        weight = total / (total + types)
        start = int(table["starts"][table_position])
        end = start + types
        successors = table["successors"][start:end]
        mle = table["counts"][start:end].astype(np.float32) / total
        probability[rows] *= np.float32(1.0 - weight)
        probability[rows[:, None], successors[None, :]] += np.float32(weight) * mle[None, :]
        totals_per_row[rows] = total
    return probability, totals_per_row


def exact_distribution(
    sequences: np.ndarray,
    prefix: int,
    seq_len: int,
    unigram: np.ndarray,
    tables: dict[int, dict],
    vocab: int,
) -> tuple[np.ndarray, np.ndarray]:
    rows = len(sequences) * seq_len
    probability = np.broadcast_to(unigram, (rows, vocab)).copy()
    highest_total = np.zeros(rows, dtype=np.float32)
    for order in range(2, MAX_ORDER + 1):
        keys = batch_context_codes(
            sequences, prefix, seq_len, order - 1, vocab, None
        )
        probability, totals = apply_witten_bell(probability, tables[order], keys)
        if order == MAX_ORDER:
            highest_total = totals
    return probability, highest_total


def quotient_distribution(
    sequences: np.ndarray,
    prefix: int,
    seq_len: int,
    unigram: np.ndarray,
    tables: dict[int, dict],
    component_map: np.ndarray,
    component_base: int,
    vocab: int,
) -> np.ndarray:
    rows = len(sequences) * seq_len
    probability = np.broadcast_to(unigram, (rows, vocab)).copy()
    for length in COMPONENT_CONTEXT_LENGTHS:
        keys = batch_context_codes(
            sequences,
            prefix,
            seq_len,
            length,
            component_base,
            component_map,
        )
        probability, _ = apply_witten_bell(probability, tables[length], keys)
    return probability


def distribution_error(probability: np.ndarray) -> float:
    return float(np.max(np.abs(probability.sum(axis=1) - 1.0)))


def target_nll(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    target_logit = logits.gather(1, targets[:, None]).squeeze(1)
    return torch.logsumexp(logits, dim=1) - target_logit


def body_log_probability(model, x: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x)
    return torch.log_softmax(logits.float(), dim=-1).reshape(-1, logits.size(-1))


def calibration_pass(
    model,
    sequences: np.ndarray,
    prefix: int,
    seq_len: int,
    batch_size: int,
    unigram: np.ndarray,
    exact_tables: dict[int, dict],
    true_tables: dict[int, dict],
    true_map: np.ndarray,
    component_base: int,
    vocab: int,
    device: torch.device,
) -> dict:
    linear_sums = {weight: 0.0 for weight in LINEAR_WEIGHTS}
    log_sums = {weight: 0.0 for weight in LOG_WEIGHTS}
    hier_configs = [
        (weight, scale, kappa)
        for weight in HIER_WEIGHTS
        for scale in QUOTIENT_SCALES
        for kappa in KAPPAS
    ]
    hier_sums = {config: 0.0 for config in hier_configs}
    tokens = 0
    max_probability_error = 0.0
    target_indices = np.arange(prefix + 1, prefix + seq_len + 1)
    for left in range(0, len(sequences), batch_size):
        active = sequences[left : left + batch_size]
        x_np = active[:, prefix : prefix + seq_len]
        targets_np = active[:, target_indices].reshape(-1).astype(np.int64)
        x = torch.as_tensor(x_np.astype(np.int64), device=device)
        targets = torch.as_tensor(targets_np, device=device)
        body_log = body_log_probability(model, x)
        exact_p, highest_total = exact_distribution(
            active, prefix, seq_len, unigram, exact_tables, vocab
        )
        true_p = quotient_distribution(
            active,
            prefix,
            seq_len,
            unigram,
            true_tables,
            true_map,
            component_base,
            vocab,
        )
        max_probability_error = max(
            max_probability_error,
            distribution_error(exact_p),
            distribution_error(true_p),
        )
        exact_log = torch.log(
            torch.as_tensor(exact_p, device=device).clamp_min_(1e-30)
        )
        true_log = torch.log(
            torch.as_tensor(true_p, device=device).clamp_min_(1e-30)
        )
        body_target = body_log.gather(1, targets[:, None]).squeeze(1).exp()
        exact_target = exact_log.gather(1, targets[:, None]).squeeze(1).exp()
        for weight in LINEAR_WEIGHTS:
            mixed = (1.0 - weight) * body_target + weight * exact_target
            linear_sums[weight] += float(-torch.log(mixed.clamp_min(1e-30)).sum())
        for weight in LOG_WEIGHTS:
            logits = (1.0 - weight) * body_log + weight * exact_log
            log_sums[weight] += float(target_nll(logits, targets).sum())
        total_tensor = torch.as_tensor(highest_total, device=device)
        for weight, scale, kappa in hier_configs:
            gate = scale * kappa / (kappa + total_tensor)
            memory_log = (1.0 - gate[:, None]) * exact_log + gate[:, None] * true_log
            logits = (1.0 - weight) * body_log + weight * memory_log
            hier_sums[(weight, scale, kappa)] += float(target_nll(logits, targets).sum())
        tokens += len(targets_np)
        print(f"[622-CAL] windows={min(left + batch_size, len(sequences))}/{len(sequences)}")
        del x, targets, body_log, exact_log, true_log
        torch.cuda.empty_cache()
    divisor = tokens * math.log(2.0)
    linear_bpc = {str(key): value / divisor for key, value in linear_sums.items()}
    log_bpc = {str(key): value / divisor for key, value in log_sums.items()}
    hier_bpc = {f"w={w},q={q},k={k}": value / divisor for (w, q, k), value in hier_sums.items()}
    best_linear = min(linear_sums, key=linear_sums.get)
    best_log = min(log_sums, key=log_sums.get)
    best_hier = min(hier_sums, key=hier_sums.get)
    return {
        "tokens": tokens,
        "linear_bpc_grid": linear_bpc,
        "log_pool_bpc_grid": log_bpc,
        "hierarchical_bpc_grid": hier_bpc,
        "best_linear_weight": best_linear,
        "best_log_weight": best_log,
        "best_hierarchical": {
            "weight": best_hier[0],
            "quotient_scale": best_hier[1],
            "kappa": best_hier[2],
        },
        "best_linear_bpc": linear_sums[best_linear] / divisor,
        "best_log_bpc": log_sums[best_log] / divisor,
        "best_hierarchical_bpc": hier_sums[best_hier] / divisor,
        "max_probability_sum_error": max_probability_error,
    }


def bootstrap_difference(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    difference = a - b
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(difference), size=(10_000, len(difference)))
    means = difference[draws].mean(axis=1)
    return {
        "mean": float(difference.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
        "win_rate": float(np.mean(difference < 0.0)),
    }


def test_pass(
    model,
    sequences: np.ndarray,
    prefix: int,
    seq_len: int,
    batch_size: int,
    unigram: np.ndarray,
    exact_tables: dict[int, dict],
    true_tables: dict[int, dict],
    shuffle_tables: dict[int, dict],
    true_map: np.ndarray,
    shuffled_map: np.ndarray,
    component_base: int,
    vocab: int,
    train_frequency: np.ndarray,
    calibration: dict,
    device: torch.device,
) -> dict:
    names = ("A_body", "B_linear_exact", "C_log_exact", "D_arem_true_T", "E_arem_shuffle_T")
    window_bpc = {name: [] for name in names}
    token_bpc = {name: [] for name in names}
    highest_totals: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    max_probability_error = 0.0
    linear_weight = float(calibration["best_linear_weight"])
    log_weight = float(calibration["best_log_weight"])
    hier = calibration["best_hierarchical"]
    weight = float(hier["weight"])
    scale = float(hier["quotient_scale"])
    kappa = float(hier["kappa"])
    target_indices = np.arange(prefix + 1, prefix + seq_len + 1)
    for left in range(0, len(sequences), batch_size):
        active = sequences[left : left + batch_size]
        x_np = active[:, prefix : prefix + seq_len]
        targets_np = active[:, target_indices].reshape(-1).astype(np.int64)
        x = torch.as_tensor(x_np.astype(np.int64), device=device)
        targets = torch.as_tensor(targets_np, device=device)
        body_log = body_log_probability(model, x)
        exact_p, highest_total = exact_distribution(
            active, prefix, seq_len, unigram, exact_tables, vocab
        )
        true_p = quotient_distribution(
            active, prefix, seq_len, unigram, true_tables, true_map, component_base, vocab
        )
        shuffle_p = quotient_distribution(
            active,
            prefix,
            seq_len,
            unigram,
            shuffle_tables,
            shuffled_map,
            component_base,
            vocab,
        )
        max_probability_error = max(
            max_probability_error,
            distribution_error(exact_p),
            distribution_error(true_p),
            distribution_error(shuffle_p),
        )
        exact_log = torch.log(torch.as_tensor(exact_p, device=device).clamp_min_(1e-30))
        true_log = torch.log(torch.as_tensor(true_p, device=device).clamp_min_(1e-30))
        shuffle_log = torch.log(torch.as_tensor(shuffle_p, device=device).clamp_min_(1e-30))
        body_nll = -body_log.gather(1, targets[:, None]).squeeze(1)
        body_target = body_nll.neg().exp()
        exact_target = exact_log.gather(1, targets[:, None]).squeeze(1).exp()
        linear_nll = -torch.log(
            ((1.0 - linear_weight) * body_target + linear_weight * exact_target).clamp_min(1e-30)
        )
        log_nll = target_nll((1.0 - log_weight) * body_log + log_weight * exact_log, targets)
        total_tensor = torch.as_tensor(highest_total, device=device)
        gate = scale * kappa / (kappa + total_tensor)
        true_memory_log = (1.0 - gate[:, None]) * exact_log + gate[:, None] * true_log
        shuffle_memory_log = (1.0 - gate[:, None]) * exact_log + gate[:, None] * shuffle_log
        true_nll = target_nll((1.0 - weight) * body_log + weight * true_memory_log, targets)
        shuffle_nll = target_nll((1.0 - weight) * body_log + weight * shuffle_memory_log, targets)
        rows = {
            "A_body": body_nll,
            "B_linear_exact": linear_nll,
            "C_log_exact": log_nll,
            "D_arem_true_T": true_nll,
            "E_arem_shuffle_T": shuffle_nll,
        }
        for name, nll in rows.items():
            bits = nll.detach().cpu().numpy() / math.log(2.0)
            token_bpc[name].append(bits)
            window_bpc[name].extend(bits.reshape(len(active), seq_len).mean(axis=1).tolist())
        highest_totals.append(highest_total)
        targets_all.append(targets_np)
        print(f"[622-TEST] windows={min(left + batch_size, len(sequences))}/{len(sequences)}")
        del x, targets, body_log, exact_log, true_log, shuffle_log
        torch.cuda.empty_cache()

    token_arrays = {name: np.concatenate(chunks) for name, chunks in token_bpc.items()}
    window_arrays = {name: np.asarray(values) for name, values in window_bpc.items()}
    totals = np.concatenate(highest_totals)
    targets = np.concatenate(targets_all)
    bpc = {name: float(values.mean()) for name, values in token_arrays.items()}
    comparisons = {
        "B_gain_over_A": bpc["A_body"] - bpc["B_linear_exact"],
        "C_gain_over_A": bpc["A_body"] - bpc["C_log_exact"],
        "D_gain_over_A": bpc["A_body"] - bpc["D_arem_true_T"],
        "D_gain_over_B": bpc["B_linear_exact"] - bpc["D_arem_true_T"],
        "D_gain_over_C": bpc["C_log_exact"] - bpc["D_arem_true_T"],
        "D_gain_over_E": bpc["E_arem_shuffle_T"] - bpc["D_arem_true_T"],
    }
    bootstrap = {
        "D_minus_C": bootstrap_difference(
            window_arrays["D_arem_true_T"], window_arrays["C_log_exact"], SEED + 1
        ),
        "D_minus_E": bootstrap_difference(
            window_arrays["D_arem_true_T"], window_arrays["E_arem_shuffle_T"], SEED + 2
        ),
    }
    context_masks = {
        "exact_order5_unseen": totals == 0,
        "exact_order5_count_1_2": (totals >= 1) & (totals <= 2),
        "exact_order5_count_3_10": (totals >= 3) & (totals <= 10),
        "exact_order5_count_gt10": totals > 10,
    }
    target_counts = train_frequency[targets]
    target_masks = {
        "target_unseen_in_5M": target_counts == 0,
        "target_count_1_5": (target_counts >= 1) & (target_counts <= 5),
        "target_count_6_100": (target_counts >= 6) & (target_counts <= 100),
        "target_count_gt100": target_counts > 100,
    }
    buckets = {}
    for label, mask in {**context_masks, **target_masks}.items():
        bucket = {"tokens": int(mask.sum())}
        if np.any(mask):
            bucket["bpc"] = {
                name: float(values[mask].mean()) for name, values in token_arrays.items()
            }
            bucket["D_gain_over_C"] = (
                bucket["bpc"]["C_log_exact"] - bucket["bpc"]["D_arem_true_T"]
            )
            bucket["D_gain_over_E"] = (
                bucket["bpc"]["E_arem_shuffle_T"] - bucket["bpc"]["D_arem_true_T"]
            )
        buckets[label] = bucket
    return {
        "tokens": int(len(targets)),
        "windows": int(len(sequences)),
        "bpc": bpc,
        "comparisons": comparisons,
        "paired_window_bootstrap": bootstrap,
        "buckets": buckets,
        "max_probability_sum_error": max_probability_error,
        "window_bpc": {name: values.tolist() for name, values in window_arrays.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--cal-windows", type=int, default=16)
    parser.add_argument("--test-windows", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", default="GLIM3_622_AREM_T_QUOTIENT_LOCAL.json")
    args = parser.parse_args()
    started = time.time()
    device = configure_device()
    checkpoint = Path(args.checkpoint).resolve()
    corpus = exact.discover_corpus(args.corpus).resolve()
    print(f"[622] device={device} gpu={torch.cuda.get_device_name(0)}")
    print(f"[622] corpus={corpus} checkpoint={checkpoint}")

    model, char2idx, vocab = arena.load_payload_and_model(checkpoint)
    model = model.to(device).eval()
    frame_audit = hangul_frame_audit(model, char2idx)
    required = TEST_END + args.seq_len + MAX_ORDER + 2
    text = read_prefix(corpus, required)
    train_ids = encode(text[:MEMORY_TRAIN_END], char2idx)
    train_frequency = np.bincount(train_ids.astype(np.int64), minlength=vocab).astype(np.uint64)
    print(f"[622-DATA] chars={len(text):,} train={len(train_ids):,} vocab={vocab:,}")

    cal_starts = make_starts(CAL_START, CAL_END, args.cal_windows, args.seq_len, 1)
    test_starts = make_starts(TEST_START, TEST_END, args.test_windows, args.seq_len, 2)
    cal_sequences, prefix = make_sequences(text, char2idx, cal_starts, args.seq_len)
    test_sequences, _ = make_sequences(text, char2idx, test_starts, args.seq_len)
    del text
    gc.collect()

    exact_models = {}
    exact_bytes = 0
    for order in range(1, MAX_ORDER + 1):
        raw = exact.build_order(train_ids, order, vocab)
        exact_models[order] = raw
        exact_bytes += int(raw["bytes"])
        print(
            f"[622-EXACT] order={order} entries={len(raw['unique']):,} "
            f"memory={raw['bytes']/2**20:.1f}MiB"
        )
    unigram = build_unigram(exact_models[1], vocab)
    exact_tables = {
        order: prepare_exact_table(exact_models[order], vocab)
        for order in range(2, MAX_ORDER + 1)
    }

    true_map, shuffled_map, component_base, shuffle_audit = make_jong_maps(
        char2idx, vocab, train_frequency
    )
    true_tables = {}
    shuffle_tables = {}
    component_bytes = 0
    for label, mapping, destination in (
        ("true", true_map, true_tables),
        ("shuffle", shuffled_map, shuffle_tables),
    ):
        for length in COMPONENT_CONTEXT_LENGTHS:
            table = build_conditional_table(
                train_ids, mapping, length, component_base, vocab
            )
            destination[length] = table
            component_bytes += int(table["bytes"])
            print(
                f"[622-{label.upper()}] context={length} rows={len(table['contexts']):,} "
                f"pairs={len(table['counts']):,} memory={table['bytes']/2**20:.1f}MiB"
            )
    del exact_models
    gc.collect()

    calibration = calibration_pass(
        model,
        cal_sequences,
        prefix,
        args.seq_len,
        args.batch_size,
        unigram,
        exact_tables,
        true_tables,
        true_map,
        component_base,
        vocab,
        device,
    )
    print(
        "[622-CAL-BEST] "
        + json.dumps(
            {
                "linear_weight": calibration["best_linear_weight"],
                "linear_bpc": calibration["best_linear_bpc"],
                "log_weight": calibration["best_log_weight"],
                "log_bpc": calibration["best_log_bpc"],
                "hierarchical": calibration["best_hierarchical"],
                "hierarchical_bpc": calibration["best_hierarchical_bpc"],
            },
            ensure_ascii=False,
        )
    )
    test = test_pass(
        model,
        test_sequences,
        prefix,
        args.seq_len,
        args.batch_size,
        unigram,
        exact_tables,
        true_tables,
        shuffle_tables,
        true_map,
        shuffled_map,
        component_base,
        vocab,
        train_frequency,
        calibration,
        device,
    )
    valid = (
        frame_audit["collisions"] == 0
        and shuffle_audit["component_value_moved_rate"] >= 0.75
        and calibration["max_probability_sum_error"] <= 2e-5
        and test["max_probability_sum_error"] <= 2e-5
    )
    gain_c = test["comparisons"]["D_gain_over_C"]
    gain_e = test["comparisons"]["D_gain_over_E"]
    ci_c = test["paired_window_bootstrap"]["D_minus_C"]["ci95_high"]
    ci_e = test["paired_window_bootstrap"]["D_minus_E"]["ci95_high"]
    if not valid:
        verdict = "GLIM3_622_INVALID_CONTRACT"
    elif gain_c >= 0.01 and gain_e >= 0.01 and ci_c < 0.0 and ci_e < 0.0:
        verdict = "GLIM3_622_AREM_T_QUOTIENT_SIGNAL"
    elif test["comparisons"]["B_gain_over_A"] > 0.0:
        verdict = "GLIM3_622_MEMORY_ONLY_NOT_GLIM"
    else:
        verdict = "GLIM3_622_KILL_NO_MEMORY_GAIN"

    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Does a target-free jongseong quotient improve frozen-101 plus exact memory "
            "over both exact-only and a frequency-matched component shuffle?"
        ),
        "configuration": {
            "seed": SEED,
            "memory_train_region": [0, MEMORY_TRAIN_END],
            "calibration_region": [CAL_START, CAL_END],
            "test_region": [TEST_START, TEST_END],
            "seq_len": args.seq_len,
            "cal_windows": args.cal_windows,
            "test_windows": args.test_windows,
            "batch_size": args.batch_size,
            "max_exact_order": MAX_ORDER,
            "component": "jongseong T",
            "component_context_lengths": list(COMPONENT_CONTEXT_LENGTHS),
            "arms": {
                "A": "frozen GLIM3-101 body",
                "B": "calibrated linear body + exact-address memory",
                "C": "calibrated log-residual body + exact-address memory",
                "D": "C plus target-free true-jongseong quotient",
                "E": "D with frequency-bin-matched shuffled jongseong ownership",
            },
        },
        "source": {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256(checkpoint),
            "corpus": str(corpus),
        },
        "audits": {
            "full_address": frame_audit,
            "shuffle": shuffle_audit,
            "no_split_overlap": (
                MEMORY_TRAIN_END <= CAL_START < CAL_END <= TEST_START < TEST_END
            ),
            "exact_full_address_vs_token_id_theorem": (
                "On injective Hangul rows, exact full-address equality and token-ID equality "
                "induce the same partition; no separate performance arm is mathematically needed."
            ),
        },
        "memory_bytes": {
            "exact_reported": exact_bytes,
            "component_tables": component_bytes,
            "total": exact_bytes + component_bytes,
        },
        "calibration": calibration,
        "test": test,
        "gates": {
            "valid": valid,
            "D_gain_over_C_ge_001": gain_c >= 0.01,
            "D_gain_over_E_ge_001": gain_e >= 0.01,
            "D_minus_C_bootstrap_upper_lt_0": ci_c < 0.0,
            "D_minus_E_bootstrap_upper_lt_0": ci_e < 0.0,
        },
        "verdict": verdict,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "5M-memory local scout on frozen GLIM3-101. A quotient pass would justify a "
            "larger C/J/T arena; it would not prove 2G scaling, semantics, BPC 1.5, or "
            "transformer superiority."
        ),
    }
    output = Path(args.output)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[622-TEST-BPC] " + json.dumps(test["bpc"], ensure_ascii=False))
    print("[622-GAINS] " + json.dumps(test["comparisons"], ensure_ascii=False))
    print("[622-BOOT] " + json.dumps(test["paired_window_bootstrap"], ensure_ascii=False))
    print(f"[622-VERDICT] {verdict}")
    print(f"[622-SAVE] {output.resolve()}")


if __name__ == "__main__":
    main()
