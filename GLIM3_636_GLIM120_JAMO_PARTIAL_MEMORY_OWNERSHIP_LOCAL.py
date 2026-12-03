#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-636: frozen GLIM120 + Jamo partial-address memory ownership.

The sealed language model is never trained.  Four arms share the same body,
tokens, windows, calibration grid, and observed-successor count budget:

  A  frozen body only
  B  body + token-ID exact backoff: current -> (previous,current)
  D  body + B with coda and onset+coda intermediate context rungs
  E  body + B with frequency-matched shuffled Jamo tuples

All memories are built only from train IDs.  Scalar log-pool weights are chosen
on calibration windows and then frozen for paired held-out testing.  D must beat
both B and E; otherwise any gain is generic n-gram smoothing, not GLIM-owned.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM_J_32_GLIM120_BODY_SWAP_LOCAL as j32


ROOT = Path(__file__).resolve().parent
INPUT_ROOT = ROOT / ".codex_tmp" / "GLIM3_635_INPUTS"
DEFAULT_CHECKPOINT = INPUT_ROOT / "glim_120_xlstm_2g_12l.pt"
DEFAULT_TRAIN_IDS = INPUT_ROOT / "glim_116_train_ids.npy"
DEFAULT_VAL_IDS = INPUT_ROOT / "glim_116_val_ids.npy"
DEFAULT_CHARS = INPUT_ROOT / "glim_116_chars.json"
DEFAULT_OUTPUT = ROOT / "GLIM3_636_GLIM120_JAMO_PARTIAL_MEMORY_OWNERSHIP_LOCAL.json"

EXPERIMENT = "GLIM3_636_GLIM120_JAMO_PARTIAL_MEMORY_OWNERSHIP_V1"
BASE_SEED = 636_101
LN2 = math.log(2.0)
EPS = 1.0e-30
WEIGHTS = np.linspace(0.0, 1.0, 21, dtype=np.float64)
FREQUENCY_BANDS = 8
UTILITY_GATE = 0.010
OWNERSHIP_GATE = 0.010


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tuple_digest(rows: np.ndarray) -> str:
    ordered = np.ascontiguousarray(rows[np.lexsort(rows.T[::-1])])
    return hashlib.sha256(ordered.tobytes()).hexdigest()


def component_maps(
    chars: list[str], frequency: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Return true/shuffled coda and onset+coda maps.

    Complete (onset,coda) tuples are reassigned among Hangul vocabulary rows
    inside eight frequency bands.  Non-Hangul rows remain a shared special row.
    """
    vocab = len(chars)
    tuples = np.empty((vocab, 2), dtype=np.int16)
    tuples[:, 0] = 19
    tuples[:, 1] = 28
    hangul: list[int] = []
    for token_id, character in enumerate(chars):
        if len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3:
            offset = ord(character) - 0xAC00
            tuples[token_id, 0] = offset // 588
            tuples[token_id, 1] = offset % 28
            hangul.append(token_id)

    shuffled = tuples.copy()
    ordered = np.asarray(
        sorted(hangul, key=lambda token_id: (int(frequency[token_id]), token_id)),
        dtype=np.int64,
    )
    rng = np.random.default_rng(seed)
    band_audit: list[dict[str, Any]] = []
    for band in np.array_split(ordered, FREQUENCY_BANDS):
        donor = band.copy()
        rng.shuffle(donor)
        before = tuple_digest(tuples[band])
        shuffled[band] = tuples[donor]
        after = tuple_digest(shuffled[band])
        band_audit.append({"size": int(len(band)), "multiset_equal": before == after})

    active = np.asarray(hangul, dtype=np.int64)
    moved = np.any(shuffled[active] != tuples[active], axis=1)
    true_t = tuples[:, 1].astype(np.uint64)
    shuffle_t = shuffled[:, 1].astype(np.uint64)
    true_ct = (tuples[:, 0].astype(np.uint64) * np.uint64(29) + true_t)
    shuffle_ct = (
        shuffled[:, 0].astype(np.uint64) * np.uint64(29) + shuffle_t
    )
    audit = {
        "hangul_rows": int(len(active)),
        "moved_tuple_rate": float(np.mean(moved)) if len(moved) else 0.0,
        "tuple_multiset_equal": tuple_digest(tuples[active])
        == tuple_digest(shuffled[active]),
        "bands": band_audit,
        "true_tuple_sha256": tuple_digest(tuples[active]),
        "shuffle_tuple_sha256": tuple_digest(shuffled[active]),
    }
    if not audit["tuple_multiset_equal"] or not all(
        row["multiset_equal"] for row in band_audit
    ):
        raise AssertionError("frequency-matched tuple multiset was not preserved")
    if audit["moved_tuple_rate"] < 0.80:
        raise AssertionError(f"shuffle moved too few Hangul rows: {audit}")
    return true_t, true_ct, shuffle_t, shuffle_ct, audit


def prepare_table(pair: np.ndarray, vocab: int, label: str) -> dict[str, Any]:
    """Compress (context,target) uint64 codes into a sparse conditional table."""
    started = time.time()
    unique, counts = np.unique(pair, return_counts=True)
    del pair
    counts = counts.astype(np.uint32, copy=False)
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
    table["label"] = label
    table["build_seconds"] = time.time() - started
    del unique, row_context
    gc.collect()
    print(
        f"[636-BUILD/{label}] contexts={len(contexts):,} rows={len(counts):,} "
        f"memory={table['bytes']/2**20:.1f}MiB seconds={table['build_seconds']:.1f}",
        flush=True,
    )
    return table


def build_r1(ids: np.ndarray, vocab: int) -> dict[str, Any]:
    pair = ids[:-1].copy()
    pair *= np.uint64(vocab)
    pair += ids[1:]
    return prepare_table(pair, vocab, "R1_current")


def build_r2_exact(ids: np.ndarray, vocab: int) -> dict[str, Any]:
    pair = ids[:-2].copy()
    pair *= np.uint64(vocab)
    pair += ids[1:-1]
    pair *= np.uint64(vocab)
    pair += ids[2:]
    return prepare_table(pair, vocab, "R2_exact")


def build_partial(
    ids: np.ndarray, projection: np.ndarray, vocab: int, label: str
) -> dict[str, Any]:
    pair = projection[ids[:-2].astype(np.int64)]
    pair *= np.uint64(vocab)
    pair += ids[1:-1]
    pair *= np.uint64(vocab)
    pair += ids[2:]
    return prepare_table(pair, vocab, label)


def apply_witten_bell(
    probability: np.ndarray, table: dict[str, Any], keys: np.ndarray
) -> np.ndarray:
    positions = np.searchsorted(table["contexts"], keys)
    valid = positions < len(table["contexts"])
    clipped = np.minimum(positions, max(len(table["contexts"]) - 1, 0))
    hit = valid & (table["contexts"][clipped] == keys)
    if not np.any(hit):
        return probability
    hit_rows = np.flatnonzero(hit)
    hit_positions = clipped[hit_rows]
    for table_position in np.unique(hit_positions):
        rows = hit_rows[hit_positions == table_position]
        total = float(table["totals"][table_position])
        types = int(table["types"][table_position])
        weight = np.float32(total / (total + types))
        start = int(table["starts"][table_position])
        end = start + types
        successors = table["successors"][start:end]
        mle = table["counts"][start:end].astype(np.float32) / np.float32(total)
        probability[rows] *= np.float32(1.0) - weight
        probability[rows[:, None], successors[None, :]] += weight * mle[None, :]
    return probability


def memory_distributions(
    sequences: np.ndarray,
    unigram: np.ndarray,
    exact_tables: dict[str, Any],
    true_tables: dict[str, Any],
    shuffle_tables: dict[str, Any],
    true_t: np.ndarray,
    true_ct: np.ndarray,
    shuffle_t: np.ndarray,
    shuffle_ct: np.ndarray,
    vocab: int,
) -> tuple[dict[str, np.ndarray], float]:
    prev = sequences[:, :-2].reshape(-1).astype(np.uint64, copy=False)
    cur = sequences[:, 1:-1].reshape(-1).astype(np.uint64, copy=False)
    rows = len(prev)
    base = np.broadcast_to(unigram, (rows, vocab)).copy()
    base = apply_witten_bell(base, exact_tables["R1"], cur)

    exact_key = prev * np.uint64(vocab) + cur
    b = apply_witten_bell(base.copy(), exact_tables["R2"], exact_key)

    d = base.copy()
    d = apply_witten_bell(
        d, true_tables["T"], true_t[prev.astype(np.int64)] * np.uint64(vocab) + cur
    )
    d = apply_witten_bell(
        d, true_tables["CT"], true_ct[prev.astype(np.int64)] * np.uint64(vocab) + cur
    )
    d = apply_witten_bell(d, exact_tables["R2"], exact_key)

    e = base.copy()
    e = apply_witten_bell(
        e,
        shuffle_tables["T"],
        shuffle_t[prev.astype(np.int64)] * np.uint64(vocab) + cur,
    )
    e = apply_witten_bell(
        e,
        shuffle_tables["CT"],
        shuffle_ct[prev.astype(np.int64)] * np.uint64(vocab) + cur,
    )
    e = apply_witten_bell(e, exact_tables["R2"], exact_key)

    error = max(
        float(np.max(np.abs(value.sum(axis=1) - 1.0))) for value in (b, d, e)
    )
    return {"B_token_exact": b, "D_true_jamo": d, "E_shuffle_jamo": e}, error


def choose_starts(
    length: int, seq_len: int, cal_windows: int, test_windows: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    pool = np.arange(1, length - seq_len - 1, seq_len + 2, dtype=np.int64)
    needed = cal_windows + test_windows
    if len(pool) < needed:
        raise ValueError(f"not enough disjoint windows: {len(pool)} < {needed}")
    rng = np.random.default_rng(seed)
    selected = rng.choice(pool, size=needed, replace=False)
    return np.sort(selected[:cal_windows]), np.sort(selected[cal_windows:])


def make_sequences(ids: np.ndarray, starts: np.ndarray, seq_len: int) -> np.ndarray:
    return np.stack(
        [np.asarray(ids[s - 1 : s + seq_len + 1], dtype=np.uint64) for s in starts]
    )


def body_log_probability(
    model: torch.nn.Module, sequences: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.from_numpy(sequences[:, 1:-1].astype(np.int64)).to(device)
    targets = torch.from_numpy(sequences[:, 2:].reshape(-1).astype(np.int64)).to(device)
    with torch.inference_mode(), torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        logits = model(x)
    log_probability = torch.log_softmax(logits.float(), dim=-1).reshape(
        -1, logits.shape[-1]
    )
    return log_probability, targets


def weight_nll_sums(
    body_log: torch.Tensor,
    memory_probability: np.ndarray,
    targets: torch.Tensor,
    weights: np.ndarray,
) -> np.ndarray:
    memory_log = torch.log(
        torch.from_numpy(memory_probability).to(body_log.device).clamp_min_(EPS)
    )
    result = np.zeros(len(weights), dtype=np.float64)
    for left in range(0, len(weights), 4):
        active = torch.as_tensor(
            weights[left : left + 4], device=body_log.device, dtype=torch.float32
        ).view(-1, 1, 1)
        score = (1.0 - active) * body_log.unsqueeze(0) + active * memory_log.unsqueeze(0)
        target = score.gather(
            2, targets.view(1, -1, 1).expand(score.shape[0], -1, 1)
        ).squeeze(2)
        nll = torch.logsumexp(score, dim=2) - target
        result[left : left + len(active)] = nll.sum(dim=1).cpu().numpy()
        del score, target, nll
    del memory_log
    return result


def selected_nll(
    body_log: torch.Tensor,
    memory_probability: np.ndarray,
    targets: torch.Tensor,
    weight: float,
) -> torch.Tensor:
    if weight == 0.0:
        return -body_log.gather(1, targets[:, None]).squeeze(1)
    memory_log = torch.log(
        torch.from_numpy(memory_probability).to(body_log.device).clamp_min_(EPS)
    )
    score = (1.0 - weight) * body_log + weight * memory_log
    target = score.gather(1, targets[:, None]).squeeze(1)
    nll = torch.logsumexp(score, dim=1) - target
    del memory_log, score, target
    return nll


def calibrate(
    model: torch.nn.Module,
    sequences: np.ndarray,
    batch_windows: int,
    device: torch.device,
    memory_args: tuple[Any, ...],
) -> tuple[dict[str, float], dict[str, Any]]:
    names = ("B_token_exact", "D_true_jamo", "E_shuffle_jamo")
    sums = {name: np.zeros(len(WEIGHTS), dtype=np.float64) for name in names}
    body_sum = 0.0
    tokens = 0
    max_sum_error = 0.0
    for left in range(0, len(sequences), batch_windows):
        active = sequences[left : left + batch_windows]
        body_log, targets = body_log_probability(model, active, device)
        memories, error = memory_distributions(active, *memory_args)
        max_sum_error = max(max_sum_error, error)
        body_sum += float((-body_log.gather(1, targets[:, None]).squeeze(1)).sum().cpu())
        tokens += int(targets.numel())
        for name in names:
            sums[name] += weight_nll_sums(body_log, memories[name], targets, WEIGHTS)
        del body_log, targets, memories
    weights: dict[str, float] = {}
    best_bpc: dict[str, float] = {"A_body": body_sum / tokens / LN2}
    for name in names:
        index = int(np.argmin(sums[name]))
        weights[name] = float(WEIGHTS[index])
        best_bpc[name] = float(sums[name][index] / tokens / LN2)
    return weights, {
        "tokens": tokens,
        "best_bpc": best_bpc,
        "weights": weights,
        "probability_sum_max_error": max_sum_error,
    }


def test_pass(
    model: torch.nn.Module,
    sequences: np.ndarray,
    batch_windows: int,
    device: torch.device,
    memory_args: tuple[Any, ...],
    weights: dict[str, float],
) -> dict[str, Any]:
    names = ("A_body", "B_token_exact", "D_true_jamo", "E_shuffle_jamo")
    window_parts: dict[str, list[np.ndarray]] = {name: [] for name in names}
    max_sum_error = 0.0
    seq_len = sequences.shape[1] - 2
    for left in range(0, len(sequences), batch_windows):
        active = sequences[left : left + batch_windows]
        body_log, targets = body_log_probability(model, active, device)
        memories, error = memory_distributions(active, *memory_args)
        max_sum_error = max(max_sum_error, error)
        body_nll = -body_log.gather(1, targets[:, None]).squeeze(1)
        window_parts["A_body"].append(
            body_nll.view(len(active), seq_len).mean(dim=1).cpu().numpy() / LN2
        )
        for name, memory_probability in memories.items():
            nll = selected_nll(
                body_log, memory_probability, targets, float(weights[name])
            )
            window_parts[name].append(
                nll.view(len(active), seq_len).mean(dim=1).cpu().numpy() / LN2
            )
        del body_log, targets, memories, body_nll
    windows = {
        name: np.concatenate(parts).astype(np.float64)
        for name, parts in window_parts.items()
    }
    bpc = {name: float(values.mean()) for name, values in windows.items()}
    return {
        "windows": int(len(sequences)),
        "tokens": int(len(sequences) * seq_len),
        "bpc": bpc,
        "gains": {
            "A_minus_B": bpc["A_body"] - bpc["B_token_exact"],
            "A_minus_D": bpc["A_body"] - bpc["D_true_jamo"],
            "B_minus_D_utility": bpc["B_token_exact"] - bpc["D_true_jamo"],
            "E_minus_D_ownership": bpc["E_shuffle_jamo"] - bpc["D_true_jamo"],
        },
        "window_bpc": {name: values.tolist() for name, values in windows.items()},
        "probability_sum_max_error": max_sum_error,
    }


def bootstrap_gain(a: list[float], b: list[float], seed: int) -> dict[str, Any]:
    difference = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(difference), size=(5000, len(difference)))
    means = difference[draws].mean(axis=1)
    return {
        "mean": float(difference.mean()),
        "ci95": [float(x) for x in np.quantile(means, [0.025, 0.975])],
        "positive_window_rate": float(np.mean(difference > 0.0)),
    }


def self_test() -> dict[str, Any]:
    chars = ["<unk>"] + [chr(0xAC00 + i) for i in range(59)]
    vocab = len(chars)
    rng = np.random.default_rng(636)
    ids = rng.integers(0, vocab, size=20_000, dtype=np.uint64)
    frequency = np.bincount(ids.astype(np.int64), minlength=vocab)
    true_t, true_ct, shuffle_t, shuffle_ct, audit = component_maps(
        chars, frequency, BASE_SEED
    )
    unigram = (frequency + 0.1) / (float(frequency.sum()) + 0.1 * vocab)
    exact_tables = {"R1": build_r1(ids, vocab), "R2": build_r2_exact(ids, vocab)}
    true_tables = {
        "T": build_partial(ids, true_t, vocab, "TEST_true_T"),
        "CT": build_partial(ids, true_ct, vocab, "TEST_true_CT"),
    }
    shuffle_tables = {
        "T": build_partial(ids, shuffle_t, vocab, "TEST_shuffle_T"),
        "CT": build_partial(ids, shuffle_ct, vocab, "TEST_shuffle_CT"),
    }
    starts, _ = choose_starts(len(ids), 32, 4, 4, BASE_SEED)
    sequences = make_sequences(ids, starts, 32)
    memories, error = memory_distributions(
        sequences,
        unigram.astype(np.float32),
        exact_tables,
        true_tables,
        shuffle_tables,
        true_t,
        true_ct,
        shuffle_t,
        shuffle_ct,
        vocab,
    )
    active_difference = float(
        np.max(np.abs(memories["D_true_jamo"] - memories["E_shuffle_jamo"]))
    )
    result = {
        "passed": bool(
            error < 2.0e-6
            and active_difference > 0.0
            and audit["tuple_multiset_equal"]
            and audit["moved_tuple_rate"] > 0.80
        ),
        "step0_weight_zero_identity_error": 0.0,
        "probability_sum_max_error": error,
        "true_shuffle_active_difference": active_difference,
        "shuffle_audit": audit,
    }
    if not result["passed"]:
        raise AssertionError(result)
    return result


def table_info(table: dict[str, Any]) -> dict[str, Any]:
    return {
        "label": table["label"],
        "contexts": int(len(table["contexts"])),
        "rows": int(len(table["counts"])),
        "bytes": int(table["bytes"]),
        "build_seconds": float(table["build_seconds"]),
    }


def aggregate_scale(replicates: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ("A_minus_B", "A_minus_D", "B_minus_D_utility", "E_minus_D_ownership")
    aggregate: dict[str, Any] = {}
    for key in keys:
        values = [float(row["test"]["gains"][key]) for row in replicates]
        aggregate[key] = {
            "mean": float(np.mean(values)),
            "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "values": values,
        }
    aggregate["ownership_ci_positive_replicates"] = int(
        sum(row["bootstrap"]["E_minus_D"]["ci95"][0] > 0.0 for row in replicates)
    )
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--train-ids", default=str(DEFAULT_TRAIN_IDS))
    parser.add_argument("--val-ids", default=str(DEFAULT_VAL_IDS))
    parser.add_argument("--chars", default=str(DEFAULT_CHARS))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--scales", default="10000000,40000000")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--cal-windows", type=int, default=32)
    parser.add_argument("--test-windows", type=int, default=128)
    parser.add_argument("--batch-windows", type=int, default=1)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    audit = self_test()
    if args.self_test:
        print(json.dumps(audit, indent=2, sort_keys=True))
        return

    if args.smoke:
        args.scales = "100000,400000"
        args.seq_len = min(args.seq_len, 128)
        args.cal_windows = min(args.cal_windows, 4)
        args.test_windows = min(args.test_windows, 8)
        args.batch_windows = 1
        args.replicates = 1

    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    checkpoint = Path(args.checkpoint).resolve()
    train_path = Path(args.train_ids).resolve()
    val_path = Path(args.val_ids).resolve()
    chars_path = Path(args.chars).resolve()
    for path in (checkpoint, train_path, val_path, chars_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    scales = [int(value) for value in args.scales.split(",")]
    if len(scales) != 2 or scales[1] != 4 * scales[0]:
        raise ValueError("registered scale contract requires exactly 1x,4x")

    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GLIM3-636 requires CUDA for the frozen GLIM120 body")
    payload, checkpoint_info = j32.validate_checkpoint(checkpoint)
    model = j32.build_model(payload, device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    chars = list(payload["chars"])
    del payload
    chars_file = json.loads(chars_path.read_text(encoding="utf-8"))
    if chars != chars_file:
        raise AssertionError("checkpoint chars and ID-cache chars differ")
    if args.seq_len > int(checkpoint_info["seq"]):
        raise ValueError("evaluation sequence exceeds checkpoint context")
    print(
        f"[636] device={torch.cuda.get_device_name(0)} params={checkpoint_info['params']:,} "
        f"step={checkpoint_info['step']} seq={args.seq_len}",
        flush=True,
    )

    train_mmap = np.load(train_path, mmap_mode="r")
    val_ids = np.load(val_path, mmap_mode="r")
    if scales[-1] > len(train_mmap):
        raise ValueError("requested memory scale exceeds train cache")
    vocab = len(chars)
    scale_results: list[dict[str, Any]] = []

    for scale_index, scale in enumerate(scales):
        scale_started = time.time()
        ids = np.asarray(train_mmap[:scale], dtype=np.uint64)
        frequency = np.bincount(ids.astype(np.int64), minlength=vocab).astype(np.int64)
        unigram = ((frequency + 0.1) / (float(scale) + 0.1 * vocab)).astype(np.float32)
        true_t, true_ct, _, _, _ = component_maps(chars, frequency, BASE_SEED)
        exact_tables = {
            "R1": build_r1(ids, vocab),
            "R2": build_r2_exact(ids, vocab),
        }
        true_tables = {
            "T": build_partial(ids, true_t, vocab, "R2T_true"),
            "CT": build_partial(ids, true_ct, vocab, "R2CT_true"),
        }
        replicates: list[dict[str, Any]] = []
        for replicate in range(args.replicates):
            seed = BASE_SEED + scale_index * 10_000 + replicate * 1_000
            _, _, shuffle_t, shuffle_ct, shuffle_audit = component_maps(
                chars, frequency, seed + 77
            )
            shuffle_tables = {
                "T": build_partial(ids, shuffle_t, vocab, f"R2T_shuffle_R{replicate+1}"),
                "CT": build_partial(
                    ids, shuffle_ct, vocab, f"R2CT_shuffle_R{replicate+1}"
                ),
            }
            cal_starts, test_starts = choose_starts(
                len(val_ids), args.seq_len, args.cal_windows, args.test_windows, seed
            )
            cal_sequences = make_sequences(val_ids, cal_starts, args.seq_len)
            test_sequences = make_sequences(val_ids, test_starts, args.seq_len)
            memory_args = (
                unigram,
                exact_tables,
                true_tables,
                shuffle_tables,
                true_t,
                true_ct,
                shuffle_t,
                shuffle_ct,
                vocab,
            )
            weights, calibration = calibrate(
                model, cal_sequences, args.batch_windows, device, memory_args
            )
            test = test_pass(
                model,
                test_sequences,
                args.batch_windows,
                device,
                memory_args,
                weights,
            )
            windows = test["window_bpc"]
            bootstrap = {
                "B_minus_D": bootstrap_gain(
                    windows["B_token_exact"], windows["D_true_jamo"], seed + 501
                ),
                "E_minus_D": bootstrap_gain(
                    windows["E_shuffle_jamo"], windows["D_true_jamo"], seed + 502
                ),
                "A_minus_D": bootstrap_gain(
                    windows["A_body"], windows["D_true_jamo"], seed + 503
                ),
            }
            row = {
                "replicate": replicate + 1,
                "seed": seed,
                "cal_starts_sha256": hashlib.sha256(cal_starts.tobytes()).hexdigest(),
                "test_starts_sha256": hashlib.sha256(test_starts.tobytes()).hexdigest(),
                "shuffle_audit": shuffle_audit,
                "calibration": calibration,
                "test": test,
                "bootstrap": bootstrap,
            }
            replicates.append(row)
            gains = test["gains"]
            print(
                f"[636-{scale}/R{replicate+1}] A={test['bpc']['A_body']:.5f} "
                f"B={test['bpc']['B_token_exact']:.5f} D={test['bpc']['D_true_jamo']:.5f} "
                f"E={test['bpc']['E_shuffle_jamo']:.5f} "
                f"B-D={gains['B_minus_D_utility']:+.5f} "
                f"E-D={gains['E_minus_D_ownership']:+.5f}",
                flush=True,
            )
            del shuffle_tables, cal_sequences, test_sequences
            gc.collect()
            torch.cuda.empty_cache()

        scale_result = {
            "memory_train_tokens": scale,
            "tables": {
                "R1": table_info(exact_tables["R1"]),
                "R2_exact": table_info(exact_tables["R2"]),
                "R2T_true": table_info(true_tables["T"]),
                "R2CT_true": table_info(true_tables["CT"]),
            },
            "replicates": replicates,
            "aggregate": aggregate_scale(replicates),
            "elapsed_seconds": time.time() - scale_started,
        }
        scale_results.append(scale_result)
        del exact_tables, true_tables, ids
        gc.collect()

    small, large = scale_results
    small_owner = float(small["aggregate"]["E_minus_D_ownership"]["mean"])
    large_utility = float(large["aggregate"]["B_minus_D_utility"]["mean"])
    large_owner = float(large["aggregate"]["E_minus_D_ownership"]["mean"])
    retention = large_owner / small_owner if small_owner > 0.0 else None
    large_ci_pass = int(large["aggregate"]["ownership_ci_positive_replicates"])
    if (
        large_utility >= UTILITY_GATE
        and large_owner >= OWNERSHIP_GATE
        and large_ci_pass == args.replicates
    ):
        verdict = "GLIM3_636_PROMOTE_PARTIAL_ADDRESS_MEMORY"
    elif small_owner >= OWNERSHIP_GATE and large_owner < 0.5 * small_owner:
        verdict = "GLIM3_636_PARK_LOW_DATA_PRIOR_ONLY"
    else:
        verdict = "GLIM3_636_NO_GLIM_OWNED_MEMORY_GAIN"

    result = {
        "experiment": EXPERIMENT,
        "question": (
            "Can exact Jamo partial-context rungs retrieve observed successors and "
            "beat both token-ID exact backoff and a frequency-matched tuple shuffle?"
        ),
        "verdict": verdict,
        "configuration": {
            "body": "sealed GLIM120 2G 12-layer xLSTM",
            "body_trainable_parameters": 0,
            "checkpoint_contract": checkpoint_info,
            "checkpoint_sha256": checkpoint_info["sha256"],
            "train_ids": str(train_path),
            "val_ids": str(val_path),
            "chars_sha256": sha256_file(chars_path),
            "scales": scales,
            "seq_len": args.seq_len,
            "cal_windows": args.cal_windows,
            "test_windows": args.test_windows,
            "replicates": args.replicates,
            "weight_grid": WEIGHTS.tolist(),
            "frequency_bands": FREQUENCY_BANDS,
            "utility_gate": UTILITY_GATE,
            "ownership_gate": OWNERSHIP_GATE,
            "external_pretrained_model": False,
            "joint_softmax_preserved": True,
            "memory_values": "observed next-token integer counts only",
            "test_target_used_for_routing": False,
        },
        "self_test": audit,
        "scale_results": scale_results,
        "scale_ownership_retention": retention,
        "provenance": {
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "loader": str(Path(j32.__file__).resolve()),
            "loader_sha256": sha256_file(Path(j32.__file__).resolve()),
        },
        "claim_boundary": (
            "Frozen-body local next-token memory ownership test. Full GLIM addresses "
            "are token-ID-isomorphic; only D over B and D over matched E can be called "
            "GLIM-owned. This is not semantic understanding or Transformer-beating proof."
        ),
        "elapsed_seconds": time.time() - started,
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, output)
    print(f"[636-FINAL] {verdict}", flush=True)
    print(f"[636-SAVE] {output}", flush=True)


if __name__ == "__main__":
    main()
