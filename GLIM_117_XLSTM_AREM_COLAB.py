#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 117: one-run fusion of the 58-bit xLSTM body and AREM.

Pipeline:
    deterministic GLIM58 address -> learned projection -> xLSTM mLSTM
    -> ordinary body distribution
    + exact order-5 Witten-Bell memory
    -> calibrated log-linear AREM distribution

The body is trained from scratch in this run.  The memory is built directly
from the same training IDs.  No pretrained checkpoint is loaded or written.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_113_MIXER_XLSTM_COLAB as g113


EXPERIMENT = "GLIM117_XLSTM_AREM_FROM_SCRATCH"
RESULT_PATH = Path("glim_117_xlstm_arem_results.json")
TRAIN_CHARS = 50_000_000
VAL_CHARS = 2_000_000
SEQ = 256
MAX_ORDER = 5
ALPHA = 0.1
EPS = 1e-30
CAL_WINDOWS = 64
TEST_WINDOWS = 256
EVAL_BATCH = 4
WEIGHTS = tuple(float(value) for value in np.linspace(0.0, 1.0, 41))
SEED = 117_1061


def corpus_candidate() -> Path:
    env = os.environ.get("GLIM_CORPUS")
    if env:
        return Path(env)
    for path in (
        Path("/content/drive/MyDrive/korean_corpus.txt"),
        Path(r"D:\COPURS_말뭉치\korean_corpus.txt"),
        g61.말뭉치경로,
    ):
        if path.exists():
            return path
    return g61.말뭉치경로


def cache_candidate() -> Path:
    env = os.environ.get("GLIM_CACHE")
    if env:
        return Path(env)
    for path in (
        Path("/content/drive/MyDrive/GLIM105/glim_105_corpus_cache_50m.npz"),
        Path("glim_117_corpus_cache_50m.npz"),
    ):
        if path.exists():
            return path
    return Path("glim_117_corpus_cache_50m.npz")


def set_sequence_length(length: int) -> None:
    g61.SEQ_LEN = length
    g61.TAU_MAX = float(length)
    g62.SEQ_LEN = length
    g113.SEQ = length


def ngram_codes(ids: np.ndarray, order: int, vocab: int) -> np.ndarray:
    width = len(ids) - order + 1
    code = np.zeros(width, dtype=np.uint64)
    radix = np.uint64(vocab)
    for offset in range(order):
        code *= radix
        code += ids[offset : offset + width].astype(np.uint64, copy=False)
    return code


def build_order(ids: np.ndarray, order: int, vocab: int) -> dict[str, Any]:
    codes = ngram_codes(ids, order, vocab)
    unique, counts = np.unique(codes, return_counts=True)
    del codes
    counts = counts.astype(np.uint32, copy=False)
    if order == 1:
        return {
            "unique": unique,
            "counts": counts,
            "total": int(counts.sum()),
            "bytes": int(unique.nbytes + counts.nbytes),
        }
    row_context = unique // np.uint64(vocab)
    contexts, starts, types = np.unique(
        row_context, return_index=True, return_counts=True
    )
    totals = np.add.reduceat(counts.astype(np.uint64), starts)
    successors = (unique % np.uint64(vocab)).astype(np.int32)
    table = {
        "contexts": contexts,
        "totals": totals,
        "types": types.astype(np.uint32, copy=False),
        "starts": starts.astype(np.int64, copy=False),
        "successors": successors,
        "counts": counts,
    }
    table["bytes"] = int(
        sum(value.nbytes for value in table.values() if hasattr(value, "nbytes"))
    )
    del unique, row_context
    return table


def build_memory(
    train: np.ndarray,
    vocab: int,
    memory_chars: int,
) -> tuple[np.ndarray, dict[int, dict[str, Any]], dict[str, Any]]:
    ids = np.asarray(train[-memory_chars:])
    started = time.time()
    raw = build_order(ids, 1, vocab)
    counts = np.zeros(vocab, dtype=np.float64)
    counts[raw["unique"].astype(np.int64)] = raw["counts"]
    unigram = (
        (counts + ALPHA) / (float(raw["total"]) + ALPHA * vocab)
    ).astype(np.float32)
    total_bytes = int(raw["bytes"])
    print(
        f"[117-MEM] order=1 entries={len(raw['unique']):,} "
        f"memory={raw['bytes']/2**20:.1f}MiB"
    )
    del raw, counts
    gc.collect()
    tables: dict[int, dict[str, Any]] = {}
    for order in range(2, MAX_ORDER + 1):
        order_started = time.time()
        table = build_order(ids, order, vocab)
        tables[order] = table
        total_bytes += int(table["bytes"])
        print(
            f"[117-MEM] order={order} pairs={len(table['counts']):,} "
            f"memory={table['bytes']/2**20:.1f}MiB "
            f"seconds={time.time()-order_started:.1f}"
        )
        gc.collect()
    return unigram, tables, {
        "train_region": [int(len(train) - memory_chars), int(len(train))],
        "chars": int(memory_chars),
        "bytes": total_bytes,
        "seconds": time.time() - started,
        "max_order": MAX_ORDER,
        "backoff": "Witten-Bell",
    }


def context_codes(
    sequences: np.ndarray,
    prefix: int,
    seq_len: int,
    length: int,
    vocab: int,
) -> np.ndarray:
    target_indices = np.arange(prefix + 1, prefix + seq_len + 1)
    code = np.zeros((len(sequences), seq_len), dtype=np.uint64)
    radix = np.uint64(vocab)
    for offset in range(length):
        code *= radix
        code += sequences[:, target_indices - length + offset].astype(
            np.uint64, copy=False
        )
    return code.reshape(-1)


def apply_witten_bell(
    probability: np.ndarray,
    table: dict[str, Any],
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
        probability[rows[:, None], successors[None, :]] += (
            np.float32(weight) * mle[None, :]
        )
        totals_per_row[rows] = total
    return probability, totals_per_row


def exact_distribution(
    sequences: np.ndarray,
    prefix: int,
    seq_len: int,
    unigram: np.ndarray,
    tables: dict[int, dict[str, Any]],
    vocab: int,
) -> tuple[np.ndarray, np.ndarray]:
    rows = len(sequences) * seq_len
    probability = np.broadcast_to(unigram, (rows, vocab)).copy()
    highest_total = np.zeros(rows, dtype=np.float32)
    for order in range(2, MAX_ORDER + 1):
        keys = context_codes(sequences, prefix, seq_len, order - 1, vocab)
        probability, totals = apply_witten_bell(probability, tables[order], keys)
        if order == MAX_ORDER:
            highest_total = totals
    return probability, highest_total


def make_sequences(
    val: np.ndarray,
    begin: int,
    end: int,
    windows: int,
    seq_len: int,
    salt: int,
) -> tuple[np.ndarray, int, np.ndarray]:
    prefix = MAX_ORDER - 1
    rng = np.random.default_rng(SEED + salt)
    starts = np.sort(
        rng.integers(
            begin + prefix,
            end - seq_len - 2,
            size=windows,
            dtype=np.int64,
        )
    )
    sequences = np.stack(
        [val[int(start) - prefix : int(start) + seq_len + 1] for start in starts]
    )
    return sequences, prefix, starts


def targets_for(sequences: np.ndarray, prefix: int, seq_len: int) -> np.ndarray:
    indices = np.arange(prefix + 1, prefix + seq_len + 1)
    return sequences[:, indices].reshape(-1).astype(np.int64)


def body_log_probability(model, x: torch.Tensor, amp: bool) -> torch.Tensor:
    with torch.inference_mode(), torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=amp
    ):
        logits = model(x)
    return torch.log_softmax(logits.float(), dim=-1).reshape(-1, logits.size(-1))


def target_nll(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    target = logits.gather(1, targets[:, None]).squeeze(1)
    return torch.logsumexp(logits, dim=1) - target


def calibration_pass(
    model,
    sequences: np.ndarray,
    prefix: int,
    seq_len: int,
    unigram: np.ndarray,
    tables: dict[int, dict[str, Any]],
    vocab: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    linear_sums = {weight: 0.0 for weight in WEIGHTS}
    log_sums = {weight: 0.0 for weight in WEIGHTS}
    max_sum_error = 0.0
    tokens = 0
    amp = device.type == "cuda" and g62.USE_BF16
    for left in range(0, len(sequences), EVAL_BATCH):
        active = sequences[left : left + EVAL_BATCH]
        targets_np = targets_for(active, prefix, seq_len)
        x = torch.as_tensor(
            active[:, prefix : prefix + seq_len].astype(np.int64), device=device
        )
        targets = torch.as_tensor(targets_np, device=device)
        body_log = body_log_probability(model, x, amp)
        memory_probability, _ = exact_distribution(
            active, prefix, seq_len, unigram, tables, vocab
        )
        max_sum_error = max(
            max_sum_error,
            float(np.max(np.abs(memory_probability.sum(axis=1) - 1.0))),
        )
        memory_log = torch.log(
            torch.as_tensor(memory_probability, device=device).clamp_min_(EPS)
        )
        body_target = body_log.gather(1, targets[:, None]).squeeze(1).exp()
        memory_target = memory_log.gather(1, targets[:, None]).squeeze(1).exp()
        for weight in WEIGHTS:
            linear = (1.0 - weight) * body_target + weight * memory_target
            linear_sums[weight] += float(-torch.log(linear.clamp_min(EPS)).sum())
            pooled = (1.0 - weight) * body_log + weight * memory_log
            log_sums[weight] += float(target_nll(pooled, targets).sum())
        tokens += len(targets_np)
        print(
            f"[117-CAL] windows={min(left+EVAL_BATCH, len(sequences))}/"
            f"{len(sequences)}"
        )
        del x, targets, body_log, memory_log
        if device.type == "cuda":
            torch.cuda.empty_cache()
    divisor = tokens * math.log(2.0)
    best_linear = min(linear_sums, key=linear_sums.get)
    best_log = min(log_sums, key=log_sums.get)
    return {
        "tokens": tokens,
        "best_linear_weight": best_linear,
        "best_linear_bpc": linear_sums[best_linear] / divisor,
        "best_arem_weight": best_log,
        "best_arem_bpc": log_sums[best_log] / divisor,
        "linear_grid": {
            str(weight): value / divisor for weight, value in linear_sums.items()
        },
        "arem_grid": {
            str(weight): value / divisor for weight, value in log_sums.items()
        },
        "max_probability_sum_error": max_sum_error,
    }


def bootstrap_difference(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    difference = a - b
    rng = np.random.default_rng(SEED + 99)
    draws = rng.integers(0, len(difference), size=(20_000, len(difference)))
    means = difference[draws].mean(axis=1)
    return {
        "mean": float(difference.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
        "window_win_rate": float(np.mean(difference < 0.0)),
    }


def test_pass(
    model,
    sequences: np.ndarray,
    prefix: int,
    seq_len: int,
    unigram: np.ndarray,
    tables: dict[int, dict[str, Any]],
    vocab: int,
    calibration: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    names = ("A_xlstm", "M_exact", "B_linear", "C_xlstm_arem")
    token_parts: dict[str, list[np.ndarray]] = {name: [] for name in names}
    window_rows: dict[str, list[float]] = {name: [] for name in names}
    totals_parts: list[np.ndarray] = []
    max_sum_error = 0.0
    amp = device.type == "cuda" and g62.USE_BF16
    linear_weight = float(calibration["best_linear_weight"])
    arem_weight = float(calibration["best_arem_weight"])
    for left in range(0, len(sequences), EVAL_BATCH):
        active = sequences[left : left + EVAL_BATCH]
        targets_np = targets_for(active, prefix, seq_len)
        x = torch.as_tensor(
            active[:, prefix : prefix + seq_len].astype(np.int64), device=device
        )
        targets = torch.as_tensor(targets_np, device=device)
        body_log = body_log_probability(model, x, amp)
        memory_probability, totals = exact_distribution(
            active, prefix, seq_len, unigram, tables, vocab
        )
        max_sum_error = max(
            max_sum_error,
            float(np.max(np.abs(memory_probability.sum(axis=1) - 1.0))),
        )
        memory_log = torch.log(
            torch.as_tensor(memory_probability, device=device).clamp_min_(EPS)
        )
        body_nll = -body_log.gather(1, targets[:, None]).squeeze(1)
        memory_nll = -memory_log.gather(1, targets[:, None]).squeeze(1)
        linear_nll = -torch.log(
            (
                (1.0 - linear_weight) * body_nll.neg().exp()
                + linear_weight * memory_nll.neg().exp()
            ).clamp_min(EPS)
        )
        arem_logits = (1.0 - arem_weight) * body_log + arem_weight * memory_log
        arem_nll = target_nll(arem_logits, targets)
        rows = {
            "A_xlstm": body_nll,
            "M_exact": memory_nll,
            "B_linear": linear_nll,
            "C_xlstm_arem": arem_nll,
        }
        for name, nll in rows.items():
            bits = nll.detach().cpu().numpy() / math.log(2.0)
            token_parts[name].append(bits)
            window_rows[name].extend(
                bits.reshape(len(active), seq_len).mean(axis=1).tolist()
            )
        totals_parts.append(totals)
        print(
            f"[117-TEST] windows={min(left+EVAL_BATCH, len(sequences))}/"
            f"{len(sequences)}"
        )
        del x, targets, body_log, memory_log
        if device.type == "cuda":
            torch.cuda.empty_cache()

    token = {name: np.concatenate(parts) for name, parts in token_parts.items()}
    windows = {
        name: np.asarray(values, dtype=np.float64)
        for name, values in window_rows.items()
    }
    totals = np.concatenate(totals_parts)
    bpc = {name: float(values.mean()) for name, values in token.items()}
    bucket_masks = {
        "order5_unseen": totals == 0,
        "order5_count_1_2": (totals >= 1) & (totals <= 2),
        "order5_count_3_10": (totals >= 3) & (totals <= 10),
        "order5_count_gt10": totals > 10,
    }
    buckets: dict[str, Any] = {}
    for label, mask in bucket_masks.items():
        row: dict[str, Any] = {"tokens": int(mask.sum())}
        if np.any(mask):
            row["bpc"] = {
                name: float(values[mask].mean()) for name, values in token.items()
            }
            row["arem_gain_over_linear"] = (
                row["bpc"]["B_linear"] - row["bpc"]["C_xlstm_arem"]
            )
        buckets[label] = row
    return {
        "tokens": int(len(totals)),
        "windows": int(len(sequences)),
        "bpc": bpc,
        "gains": {
            "linear_over_xlstm": bpc["A_xlstm"] - bpc["B_linear"],
            "arem_over_xlstm": bpc["A_xlstm"] - bpc["C_xlstm_arem"],
            "arem_over_linear": bpc["B_linear"] - bpc["C_xlstm_arem"],
        },
        "paired_window_bootstrap": {
            "arem_minus_linear": bootstrap_difference(
                windows["C_xlstm_arem"], windows["B_linear"]
            )
        },
        "buckets": buckets,
        "max_probability_sum_error": max_sum_error,
    }


def self_test() -> None:
    ids = np.asarray(([1, 2, 1, 2, 3, 1, 2, 1] * 128), dtype=np.int32)
    vocab = 5
    unigram, tables, _ = build_memory(ids, vocab, len(ids))
    seq_len = 16
    prefix = MAX_ORDER - 1
    sequences = np.stack((ids[: prefix + seq_len + 1], ids[8 : 8 + prefix + seq_len + 1]))
    probability, _ = exact_distribution(
        sequences, prefix, seq_len, unigram, tables, vocab
    )
    error = float(np.max(np.abs(probability.sum(axis=1) - 1.0)))
    if error > 2e-6 or not np.isfinite(probability).all():
        raise AssertionError(f"memory probability contract failed: {error}")
    body = torch.log_softmax(torch.randn(7, vocab), dim=-1)
    memory = torch.log(torch.full((7, vocab), 1.0 / vocab))
    if not torch.allclose((1.0 - 0.0) * body + 0.0 * memory, body):
        raise AssertionError("AREM zero-weight identity failed")
    print(f"[117-SELF-TEST] PASS sum_error={error:.3e}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return

    started = time.time()
    g61.학습글자수 = TRAIN_CHARS
    g61.검증글자수 = VAL_CHARS
    g61.말뭉치경로 = corpus_candidate()
    g61.캐시경로 = cache_candidate()
    g61.LR = 8e-4
    g62.LR = 8e-4
    g62.USE_BF16 = True
    g62.SEED = g61.SEED
    set_sequence_length(SEQ)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GLIM117 full run requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[117] device={device} gpu={torch.cuda.get_device_name(0)}")
    print("[117] GLIM58 -> xLSTM -> exact memory -> AREM log fusion")
    print("[117] no pretrained checkpoint; no checkpoint will be written")

    train, val, chars = g61.말뭉치준비()
    vocab = len(chars)
    freq = np.bincount(train, minlength=vocab)
    cutoff = np.quantile(freq[freq > 0], g62.꼬리분위)
    tail_mask = torch.from_numpy(freq <= cutoff)
    total_steps = len(g61.창만들기(train, g61.TRAIN_STRIDE)) // g61.BATCH_SIZE
    steps = 60 if args.smoke else (args.steps or total_steps)
    print(
        f"[117-PLAN] train={len(train):,} val={len(val):,} vocab={vocab:,} "
        f"steps={steps:,} seq={SEQ}"
    )

    g61.시드고정(g61.SEED)
    structure = g62.구조표만들기(chars, "bits58").to(device)
    model = g113.MixerXLSTM(structure, SEQ, 8, 0, 4).to(device)
    body_training = g113._학습(
        "XLSTM", model, train, val, tail_mask, device, steps, 10 if args.smoke else 200
    )
    model.eval()
    gc.collect()
    torch.cuda.empty_cache()

    memory_chars = min(len(train), 1_000_000 if args.smoke else TRAIN_CHARS)
    unigram, tables, memory_audit = build_memory(train, vocab, memory_chars)
    cal_windows = 4 if args.smoke else CAL_WINDOWS
    test_windows = 8 if args.smoke else TEST_WINDOWS
    split = len(val) // 2
    cal_sequences, prefix, cal_starts = make_sequences(
        val, 0, split, cal_windows, SEQ, 1
    )
    test_sequences, _, test_starts = make_sequences(
        val, split, len(val), test_windows, SEQ, 2
    )
    calibration = calibration_pass(
        model, cal_sequences, prefix, SEQ, unigram, tables, vocab, device
    )
    print(
        "[117-CAL-BEST] "
        + json.dumps(
            {
                "linear_weight": calibration["best_linear_weight"],
                "linear_bpc": calibration["best_linear_bpc"],
                "arem_weight": calibration["best_arem_weight"],
                "arem_bpc": calibration["best_arem_bpc"],
            }
        )
    )
    test = test_pass(
        model,
        test_sequences,
        prefix,
        SEQ,
        unigram,
        tables,
        vocab,
        calibration,
        device,
    )
    valid = bool(
        int(cal_starts.max()) < split
        and int(test_starts.min()) >= split
        and calibration["max_probability_sum_error"] <= 2e-5
        and test["max_probability_sum_error"] <= 2e-5
    )
    extra = float(test["gains"]["arem_over_linear"])
    ci_high = float(
        test["paired_window_bootstrap"]["arem_minus_linear"]["ci95_high"]
    )
    if not valid:
        verdict = "GLIM117_INVALID_CONTRACT"
    elif extra >= 0.02 and ci_high < 0.0:
        verdict = "GLIM117_XLSTM_AREM_FUSION_PASS"
    elif test["gains"]["arem_over_xlstm"] > 0.0:
        verdict = "GLIM117_PARK_FUSION_WITHOUT_AREM_EDGE"
    else:
        verdict = "GLIM117_KILL_NO_FUSION_GAIN"

    payload = {
        "experiment_name": EXPERIMENT,
        "question": (
            "Does AREM log-memory arbitration improve a from-scratch GLIM58+xLSTM "
            "body over both the body and ordinary linear memory mixing?"
        ),
        "smoke": args.smoke,
        "configuration": {
            "pipeline": "GLIM58 -> xLSTM mLSTM -> AREM exact-memory log fusion",
            "checkpoint_loaded": False,
            "checkpoint_written": False,
            "train_chars": int(len(train)),
            "val_chars": int(len(val)),
            "seq_len": SEQ,
            "steps": int(steps),
            "vocab": vocab,
            "params": g113._개수(model),
            "calibration_windows": cal_windows,
            "test_windows": test_windows,
            "calibration_region": [0, split],
            "test_region": [split, len(val)],
        },
        "body_training": body_training,
        "memory": memory_audit,
        "calibration": calibration,
        "test": test,
        "gates": {
            "valid": valid,
            "arem_gain_over_linear_ge_002": extra >= 0.02,
            "arem_minus_linear_bootstrap_upper_lt_0": ci_high < 0.0,
        },
        "verdict": verdict,
        "seconds": time.time() - started,
        "claim_boundary": (
            "50M from-scratch fusion arena. It tests output arbitration, not full-binary "
            "compute, 2G scaling, BPC 1.5, or transformer superiority."
        ),
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[117-BPC] " + json.dumps(test["bpc"]))
    print("[117-GAIN] " + json.dumps(test["gains"]))
    print(f"[117-VERDICT] {verdict}")
    print(f"[117-SAVE] {RESULT_PATH}")


if __name__ == "__main__":
    main()
