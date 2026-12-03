#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-638 VDJAL: variable-depth Jamo-address ledger oracle preflight.

The sealed GLIM136 body is loaded strictly and never trained.  Train-only
variable-depth successor ledgers are built for exact token contexts, true
onset+coda contexts, and a frequency-matched shuffled onset+coda control.
Calibration selects target-free test-time log-pool weights.  A target-open
oracle is reported only as a diagnostic upper bound, never as a valid model.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM_148_XL136_AREM_LOCAL as bodylib
import GLIM_155_BCTM_PREFLIGHT_LOCAL as bctm
import GLIM3_636_GLIM120_JAMO_PARTIAL_MEMORY_OWNERSHIP_LOCAL as g636


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM3_638_VDJAL_ORACLE_PREFLIGHT_LOCAL.json"
SMOKE_OUTPUT = ROOT / "GLIM3_638_VDJAL_ORACLE_PREFLIGHT_SMOKE.json"
EXPERIMENT = "GLIM3_638_VDJAL_ORACLE_PREFLIGHT_V1"
TRAIN_CHARS = 10_000_000
MAX_DEPTH = 8
CAL_WINDOWS = 8
TEST_WINDOWS = 32
CHUNK_TARGETS = 500_000
SEED = 638_108_032
EPS = 1.0e-30
LN2 = math.log(2.0)
SIDE_WEIGHTS = np.asarray([0.0, 0.05, 0.10, 0.15, 0.20], dtype=np.float32)
JAMO_WEIGHTS = np.asarray([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[638-SAVE] {path.resolve()}", flush=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def projected_queries(
    sequences: np.ndarray,
    projection: np.ndarray,
    prefix: int,
    seq_len: int,
    depth: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    target_indices = np.arange(prefix + 1, prefix + seq_len + 1)
    contexts = np.stack(
        [projection[sequences[:, target_indices - offset]] for offset in range(depth, 0, -1)],
        axis=-1,
    ).reshape(-1, depth)
    h1, h2 = bctm._hash_context_matrix(contexts)
    keys = np.empty(len(h1), dtype=bctm.KEY_DTYPE)
    keys["h1"], keys["h2"] = h1, h2
    unique, inverse = np.unique(keys, return_inverse=True)
    collision = len(np.unique(contexts, axis=0)) != len(unique)
    if collision:
        raise RuntimeError(f"projected query double-hash collision depth={depth}")
    return unique, inverse.astype(np.int32, copy=False), {
        "query_rows": int(len(contexts)),
        "unique_query_contexts": int(len(unique)),
        "query_context_sha256": array_sha256(contexts),
        "double_hash_collision": False,
    }


def count_projected_depth(
    projected_train: np.ndarray,
    target_train: np.ndarray,
    unique_queries: np.ndarray,
    vocab: int,
    depth: int,
    chunk_targets: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    started = time.time()
    query_count = len(unique_queries)
    flat_size = query_count * vocab
    counts = np.zeros(flat_size, dtype=np.uint32)
    matched = 0
    chunks = 0
    for left in range(depth, len(target_train), chunk_targets):
        right = min(len(target_train), left + chunk_targets)
        segment = projected_train[left - depth : right]
        windows = np.lib.stride_tricks.sliding_window_view(segment, depth + 1)
        contexts = windows[:, :depth]
        h1, h2 = bctm._hash_context_matrix(contexts)
        keys = np.empty(len(h1), dtype=bctm.KEY_DTYPE)
        keys["h1"], keys["h2"] = h1, h2
        successors = target_train[left:right].astype(np.int64, copy=False)
        locations = np.searchsorted(unique_queries, keys)
        in_range = locations < query_count
        valid = np.zeros(len(keys), dtype=bool)
        if np.any(in_range):
            rows = np.flatnonzero(in_range)
            valid[rows] = unique_queries[locations[rows]] == keys[rows]
        if np.any(valid):
            flat = locations[valid].astype(np.int64) * vocab + successors[valid]
            indices, amount = np.unique(flat, return_counts=True)
            counts[indices] += amount.astype(np.uint32, copy=False)
            matched += int(len(flat))
        chunks += 1
        del segment, windows, contexts, h1, h2, keys, successors, locations, valid
    matrix = counts.reshape(query_count, vocab)
    totals = matrix.sum(axis=1, dtype=np.uint64)
    active = totals >= bctm.MIN_CONTEXT_COUNT
    return counts, {
        "depth": depth,
        "unique_query_contexts": int(query_count),
        "active_repeated_contexts": int(np.count_nonzero(active)),
        "successor_entries": int(np.count_nonzero(matrix[active])) if np.any(active) else 0,
        "matched_train_positions": matched,
        "chunks": chunks,
        "seconds": time.time() - started,
        "dense_counter_bytes": int(counts.nbytes),
    }


def build_ledger(
    train: np.ndarray,
    eval_sequences: np.ndarray,
    projection: np.ndarray,
    prefix: int,
    seq_len: int,
    vocab: int,
    max_depth: int,
    chunk_targets: int,
    label: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    started = time.time()
    projected_train = projection[train.astype(np.int64, copy=False)]
    frequency = np.bincount(train.astype(np.int64, copy=False), minlength=vocab)
    unigram = frequency.astype(np.float64) + 0.5
    unigram /= unigram.sum()
    rows = len(eval_sequences) * seq_len
    probability = np.broadcast_to(unigram.astype(np.float32), (rows, vocab)).copy()
    highest_live = np.zeros(rows, dtype=np.int16)
    audits: list[dict[str, Any]] = []
    for depth in range(1, max_depth + 1):
        unique, inverse, query_audit = projected_queries(
            eval_sequences, projection, prefix, seq_len, depth
        )
        counts, audit = count_projected_depth(
            projected_train, train, unique, vocab, depth, chunk_targets
        )
        totals = bctm._apply_depth(probability, counts, inverse, vocab, audit)
        highest_live[totals >= bctm.MIN_CONTEXT_COUNT] = depth
        audit.update(query_audit)
        audits.append(audit)
        print(
            f"[638-BUILD/{label}/d{depth}] active={audit['active_repeated_contexts']:,} "
            f"cover={audit['coverage']:.3f} sec={audit['seconds']:.1f}", flush=True
        )
        del unique, inverse, counts, totals
        gc.collect()
    sum_error = float(np.max(np.abs(probability.sum(axis=1) - 1.0)))
    return probability, highest_live, {
        "label": label,
        "train_positions": int(len(train)),
        "max_depth": int(max_depth),
        "depths": audits,
        "highest_live_depth_histogram": {
            str(depth): int(np.sum(highest_live == depth)) for depth in range(max_depth + 1)
        },
        "probability_sum_max_error": sum_error,
        "build_seconds": time.time() - started,
        "heldout_targets_used_by_builder": False,
    }


def load_body(chars: list[str], device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    path = bodylib.CHECKPOINT_PATH
    payload = torch.load(path, map_location="cpu", weights_only=False)
    expected_chars = bodylib._chars_sha256(chars)
    if payload.get("chars_sha256") != expected_chars:
        raise RuntimeError("checkpoint vocabulary mismatch")
    model = bodylib.g136._fresh(chars, device)
    result = model.load_state_dict(payload["model_state"], strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"non-strict checkpoint load: {result}")
    params = sum(parameter.numel() for parameter in model.parameters())
    if params != bodylib.g136.SEALED_PARAMS:
        raise RuntimeError(f"parameter mismatch {params} != {bodylib.g136.SEALED_PARAMS}")
    model.eval()
    return model, {
        "path": str(path.resolve()),
        "sha256": file_sha256(path),
        "state_key": "model_state",
        "strict": True,
        "params": params,
        "chars_sha256": expected_chars,
    }


def score_grid(
    model: torch.nn.Module,
    sequences: np.ndarray,
    exact: np.ndarray,
    structure: np.ndarray,
    exact_depth: np.ndarray,
    structure_depth: np.ndarray,
    prefix: int,
    device: torch.device,
    selected: tuple[float, float] | None,
    oracle: bool,
) -> dict[str, Any]:
    sums = np.zeros((len(SIDE_WEIGHTS), len(JAMO_WEIGHTS)), dtype=np.float64)
    body_sum = 0.0
    tokens = 0
    selected_parts: list[np.ndarray] = []
    body_parts: list[np.ndarray] = []
    oracle_parts: list[np.ndarray] = []
    batch_windows = 2
    seq_len = bodylib.g136.SEQ
    offset = 0
    for left in range(0, len(sequences), batch_windows):
        active = sequences[left : left + batch_windows]
        rows = len(active) * seq_len
        x_np = active[:, prefix : prefix + seq_len].astype(np.int64)
        target_np = bctm._targets(active, prefix, seq_len)
        x = torch.as_tensor(x_np, device=device)
        targets = torch.as_tensor(target_np, device=device)
        body_log = bodylib._amp_body_log_probability(model, x)
        body_nll = -body_log.gather(1, targets[:, None]).squeeze(1)
        exact_log = torch.log(torch.as_tensor(exact[offset:offset+rows], device=device).clamp_min(EPS))
        struct_log = torch.log(torch.as_tensor(structure[offset:offset+rows], device=device).clamp_min(EPS))
        eligible_np = structure_depth[offset:offset+rows] > exact_depth[offset:offset+rows]
        eligible = torch.as_tensor(eligible_np, device=device)[:, None]
        local_oracle = body_nll.clone()
        chosen_nll = None
        for wi, side_weight in enumerate(SIDE_WEIGHTS):
            for ji, jamo_weight in enumerate(JAMO_WEIGHTS):
                hybrid = torch.where(
                    eligible,
                    (1.0 - float(jamo_weight)) * exact_log + float(jamo_weight) * struct_log,
                    exact_log,
                )
                logits = (1.0 - float(side_weight)) * body_log + float(side_weight) * hybrid
                target = logits.gather(1, targets[:, None]).squeeze(1)
                nll = torch.logsumexp(logits, dim=1) - target
                sums[wi, ji] += float(nll.sum())
                if oracle:
                    local_oracle = torch.minimum(local_oracle, nll)
                if selected is not None and abs(float(side_weight)-selected[0]) < 1e-8 and abs(float(jamo_weight)-selected[1]) < 1e-8:
                    chosen_nll = nll
        if selected is not None:
            if chosen_nll is None:
                raise RuntimeError("selected grid point missing")
            selected_parts.append(chosen_nll.detach().cpu().numpy() / LN2)
            body_parts.append(body_nll.detach().cpu().numpy() / LN2)
        if oracle:
            oracle_parts.append(local_oracle.detach().cpu().numpy() / LN2)
        body_sum += float(body_nll.sum())
        tokens += rows
        offset += rows
        del x, targets, body_log, body_nll, exact_log, struct_log, eligible
        torch.cuda.empty_cache()
    best_index = np.unravel_index(int(np.argmin(sums)), sums.shape)
    best = (float(SIDE_WEIGHTS[best_index[0]]), float(JAMO_WEIGHTS[best_index[1]]))
    result: dict[str, Any] = {
        "tokens": tokens,
        "body_bpc": body_sum / tokens / LN2,
        "best": {"side_weight": best[0], "jamo_weight": best[1]},
        "best_bpc": float(sums[best_index] / tokens / LN2),
        "eligible_rate": float(np.mean(structure_depth > exact_depth)),
    }
    if selected is not None:
        selected_bits = np.concatenate(selected_parts)
        body_bits = np.concatenate(body_parts)
        result["selected_bpc"] = float(selected_bits.mean())
        result["selected_gain_over_body"] = float(body_bits.mean() - selected_bits.mean())
        result["window_bpc"] = selected_bits.reshape(len(sequences), seq_len).mean(axis=1).tolist()
        result["body_window_bpc"] = body_bits.reshape(len(sequences), seq_len).mean(axis=1).tolist()
    if oracle:
        oracle_bits = np.concatenate(oracle_parts)
        result["target_open_grid_oracle_bpc"] = float(oracle_bits.mean())
        result["target_open_grid_oracle_gain_over_body"] = float(result["body_bpc"] - oracle_bits.mean())
    return result


def run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    bodylib.g136._configure()
    train_chars = 100_000 if args.smoke else args.train_chars
    max_depth = 3 if args.smoke else args.max_depth
    cal_windows = 2 if args.smoke else args.cal_windows
    test_windows = 4 if args.smoke else args.test_windows
    output = SMOKE_OUTPUT if args.smoke else OUTPUT
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    train, val, chars = bctm._load_data_light(train_chars)
    model, checkpoint = load_body(chars, device)
    vocab = len(chars)
    frequency = np.bincount(train.astype(np.int64, copy=False), minlength=vocab)
    _, true_ct, _, shuffle_ct, shuffle_audit = g636.component_maps(chars, frequency, SEED)
    exact_projection = np.arange(vocab, dtype=np.uint64)
    true_projection = true_ct.astype(np.uint64, copy=False)
    shuffle_projection = shuffle_ct.astype(np.uint64, copy=False)
    cal_starts, test_starts, split = bctm._heldout_starts(
        val, max_depth, cal_windows, test_windows
    )
    cal = bctm._sequences(val, cal_starts, max_depth, bodylib.g136.SEQ)
    test = bctm._sequences(val, test_starts, max_depth, bodylib.g136.SEQ)
    combined = np.concatenate((cal, test), axis=0)
    ledgers: dict[str, np.ndarray] = {}
    depths: dict[str, np.ndarray] = {}
    build: dict[str, Any] = {}
    for label, projection in (
        ("B_exact", exact_projection),
        ("D_true", true_projection),
        ("E_shuffle", shuffle_projection),
    ):
        ledgers[label], depths[label], build[label] = build_ledger(
            train, combined, projection, max_depth, bodylib.g136.SEQ,
            vocab, max_depth, args.chunk_targets, label,
        )
    cal_rows = len(cal) * bodylib.g136.SEQ
    cal_scores = {}
    selected = {}
    for name, structure_label in (("D_true", "D_true"), ("E_shuffle", "E_shuffle")):
        row = score_grid(
            model, cal, ledgers["B_exact"][:cal_rows], ledgers[structure_label][:cal_rows],
            depths["B_exact"][:cal_rows], depths[structure_label][:cal_rows],
            max_depth, device, None, False,
        )
        cal_scores[name] = row
        selected[name] = (float(row["best"]["side_weight"]), float(row["best"]["jamo_weight"]))
    test_scores = {}
    for name, structure_label in (("D_true", "D_true"), ("E_shuffle", "E_shuffle")):
        test_scores[name] = score_grid(
            model, test, ledgers["B_exact"][cal_rows:], ledgers[structure_label][cal_rows:],
            depths["B_exact"][cal_rows:], depths[structure_label][cal_rows:],
            max_depth, device, selected[name], True,
        )
    d = test_scores["D_true"]
    e = test_scores["E_shuffle"]
    exact_cal = score_grid(
        model, cal, ledgers["B_exact"][:cal_rows], ledgers["B_exact"][:cal_rows],
        depths["B_exact"][:cal_rows], depths["B_exact"][:cal_rows],
        max_depth, device, None, False,
    )
    exact_selected = (float(exact_cal["best"]["side_weight"]), 0.0)
    exact_test = score_grid(
        model, test, ledgers["B_exact"][cal_rows:], ledgers["B_exact"][cal_rows:],
        depths["B_exact"][cal_rows:], depths["B_exact"][cal_rows:],
        max_depth, device, exact_selected, False,
    )
    b_bpc = float(exact_test["selected_bpc"])
    d_bpc = float(d["selected_bpc"])
    e_bpc = float(e["selected_bpc"])
    valid = bool(
        checkpoint["strict"]
        and split["target_overlap"] is False
        and all(item["probability_sum_max_error"] <= 2e-5 for item in build.values())
        and math.isfinite(b_bpc + d_bpc + e_bpc)
        and shuffle_audit["tuple_multiset_equal"]
    )
    ownership = e_bpc - d_bpc
    utility = b_bpc - d_bpc
    oracle_gap = float(d["target_open_grid_oracle_gain_over_body"])
    if not valid:
        status = "INVALID"
    elif utility <= 0.0 or ownership <= 0.0:
        status = "DEAD_NO_UTILITY_OR_OWNERSHIP"
    elif oracle_gap < 0.05:
        status = "DEAD_LOW_ORACLE_CEILING"
    else:
        status = "SURVIVES_TO_40M"
    payload = {
        "experiment_name": EXPERIMENT,
        "smoke": bool(args.smoke),
        "config": {
            "train_chars": train_chars,
            "max_depth": max_depth,
            "cal_windows": cal_windows,
            "test_windows": test_windows,
            "seq": bodylib.g136.SEQ,
            "side_weights": SIDE_WEIGHTS.tolist(),
            "jamo_weights": JAMO_WEIGHTS.tolist(),
            "seed": SEED,
        },
        "checkpoint": checkpoint,
        "gpu": {"name": gpu_name, "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")},
        "split": {**split, "heldout_targets_used_by_builder": False},
        "shuffle_audit": shuffle_audit,
        "build": build,
        "calibration": {"B_exact": exact_cal, **cal_scores},
        "test": {"B_exact": exact_test, **test_scores},
        "verdict": {
            "status": "SMOKE_PASS" if args.smoke and valid else status,
            "valid": valid,
            "bpc": {"A_body": d["body_bpc"], "B_exact": b_bpc, "D_true": d_bpc, "E_shuffle": e_bpc},
            "B_minus_D_utility": utility,
            "E_minus_D_ownership": ownership,
            "D_target_open_oracle_gain_over_body": oracle_gap,
        },
        "audits": {
            "external_pretrained_model_weight_embedding_teacher": False,
            "body_frozen": True,
            "train_counts_only": True,
            "test_target_used_for_route": False,
            "target_open_oracle_is_diagnostic_only": True,
        },
        "claim_boundary": (
            "Frozen GLIM136, 10M train-count VDJAL preflight. Target-open oracle is an invalid "
            "diagnostic upper bound. No joint-training, 2G, slope, or BPC1.5 claim."
        ),
    }
    save_once(output, payload)
    print(
        f"[638] A={d['body_bpc']:.6f} B={b_bpc:.6f} D={d_bpc:.6f} E={e_bpc:.6f} "
        f"B-D={utility:+.6f} E-D={ownership:+.6f} oracle={oracle_gap:+.6f}", flush=True
    )
    print(f"[638-VERDICT] {payload['verdict']['status']}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--max-depth", type=int, default=MAX_DEPTH)
    parser.add_argument("--cal-windows", type=int, default=CAL_WINDOWS)
    parser.add_argument("--test-windows", type=int, default=TEST_WINDOWS)
    parser.add_argument("--chunk-targets", type=int, default=CHUNK_TARGETS)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    run(args)


if __name__ == "__main__":
    main()
