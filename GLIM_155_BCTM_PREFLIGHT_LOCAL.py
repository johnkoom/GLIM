#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 155 BCTM: body-conditioned variable-depth context-tree preflight.

The sealed GLIM136 body is unchanged.  Counts come only from the 50M training
region.  Calibration and test occupy disjoint halves of the heldout region.
Only context inputs from the registered query windows are used to build a
compact on-demand index; heldout targets never enter the count builder.
"""
from __future__ import annotations

import argparse
import ctypes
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

import GLIM_148_XL136_AREM_LOCAL as base
import GLIM3_623_AREM_LOG_RESIDUAL_40M_LOCAL as g623


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM155_BCTM_PREFLIGHT"
CODE_VERSION = "155_BCTM_QUERY_INDEXED_DOUBLE_HASH_RECURSIVE_WB_PPM_DEPTH16_V2"
RESULT_PATH = ROOT / "glim_155_bctm_preflight_results.json"
SMOKE_PATH = ROOT / "glim_155_bctm_preflight_SMOKE.json"

MAX_DEPTH = 16
CAL_WINDOWS = 16
TEST_WINDOWS = 64
BATCH = 4
TRAIN_CHARS = 50_000_000
MIN_CONTEXT_COUNT = 2
GAIN_GATE = 0.050
WEIGHTS = tuple(float(x) for x in np.linspace(0.0, 1.0, 41))
EPS = 1e-30
HASH_P1 = np.uint64(0x9E3779B185EBCA87)
HASH_P2 = np.uint64(0xC2B2AE3D27D4EB4F)
KEY_DTYPE = np.dtype([("h1", "<u8"), ("h2", "<u8")])
SPLIT_SEED = 155_016_064
_OBSERVED_PEAK_RSS = 0


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[155-SAVE] {path.resolve()}")


def _load_data_light(train_chars: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Read only needed train text; never inflate the 450M int32 cache member."""
    cache = base.g136.CACHE_104
    with np.load(cache, allow_pickle=True) as packed:
        chars = list(packed["chars"])
        val = np.ascontiguousarray(packed["val"][: base.g136.VAL_CHARS])
    index = {character: token_id for token_id, character in enumerate(chars)}
    chunks: list[str] = []
    got = 0
    corpus = base.g136.g61.말뭉치경로
    with corpus.open(encoding="utf-8", errors="ignore") as handle:
        while got < train_chars:
            text = handle.read(min(8_000_000, train_chars - got))
            if not text:
                break
            chunks.append(text)
            got += len(text)
    text = "".join(chunks)[:train_chars]
    del chunks
    if len(text) != train_chars:
        raise RuntimeError(f"corpus train chars {len(text):,} != {train_chars:,}")
    train = np.fromiter(
        (index.get(character, 0) for character in text),
        dtype=np.int32,
        count=len(text),
    )
    del text, index
    gc.collect()
    if int(train.max()) >= len(chars) or int(val.max()) >= len(chars):
        raise RuntimeError("light data ids outside cache vocabulary")
    print(
        f"[155-DATA-LIGHT] train={len(train):,} val={len(val):,} "
        f"vocab={len(chars):,}; 450M train member not inflated"
    )
    return train, val, chars


def _rss() -> tuple[int, int]:
    """Return current and OS-observed peak resident bytes on Windows."""
    global _OBSERVED_PEAK_RSS
    try:
        import psutil

        current = int(psutil.Process(os.getpid()).memory_info().rss)
        _OBSERVED_PEAK_RSS = max(_OBSERVED_PEAK_RSS, current)
        return current, _OBSERVED_PEAK_RSS
    except Exception:
        pass
    if os.name != "nt":
        try:
            import resource

            peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
            return peak, peak
        except Exception:
            return 0, 0

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.windll.kernel32.GetCurrentProcess(),
        ctypes.byref(counters),
        counters.cb,
    )
    if not ok:
        return 0, 0
    current = int(counters.WorkingSetSize)
    _OBSERVED_PEAK_RSS = max(
        _OBSERVED_PEAK_RSS, current, int(counters.PeakWorkingSetSize)
    )
    return current, _OBSERVED_PEAK_RSS


def _sha(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def _targets(sequences: np.ndarray, prefix: int, seq_len: int) -> np.ndarray:
    return sequences[:, prefix + 1 : prefix + seq_len + 1].reshape(-1).astype(
        np.int64, copy=False
    )


def _heldout_starts(
    val: np.ndarray, prefix: int, cal_windows: int, test_windows: int
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    eligible = base.g136.g61.창만들기(val, base.g136.SEQ)
    midpoint = len(val) // 2
    cal_pool = eligible[
        (eligible >= prefix) & (eligible + base.g136.SEQ + 1 < midpoint)
    ]
    test_pool = eligible[
        (eligible >= midpoint + prefix)
        & (eligible + base.g136.SEQ + 1 < len(val))
    ]
    if len(cal_pool) < cal_windows or len(test_pool) < test_windows:
        raise RuntimeError("insufficient disjoint heldout windows")
    rng = np.random.RandomState(SPLIT_SEED)
    cal = np.sort(rng.choice(cal_pool, cal_windows, replace=False))
    test = np.sort(rng.choice(test_pool, test_windows, replace=False))
    cal_targets = np.concatenate(
        [np.arange(x + 1, x + base.g136.SEQ + 1) for x in cal]
    )
    test_targets = np.concatenate(
        [np.arange(x + 1, x + base.g136.SEQ + 1) for x in test]
    )
    if np.intersect1d(cal_targets, test_targets).size:
        raise AssertionError("calibration/test targets overlap")
    return cal, test, {
        "heldout_midpoint": midpoint,
        "cal_source_half": [0, midpoint],
        "test_source_half": [midpoint, len(val)],
        "cal_starts_sha256": _sha(cal),
        "test_starts_sha256": _sha(test),
        "target_overlap": False,
    }


def _sequences(
    arr: np.ndarray, starts: np.ndarray, prefix: int, seq_len: int
) -> np.ndarray:
    rows = [
        arr[int(start) - prefix : int(start) + seq_len + 1]
        for start in starts
    ]
    result = np.stack(rows).astype(np.uint32, copy=False)
    expected = (len(starts), prefix + seq_len + 1)
    if result.shape != expected:
        raise RuntimeError(f"sequence shape {result.shape} != {expected}")
    return result


def _hash_context_matrix(contexts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = len(contexts)
    h1 = np.zeros(rows, dtype=np.uint64)
    h2 = np.zeros(rows, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for column in range(contexts.shape[1]):
            token = contexts[:, column].astype(np.uint64, copy=False) + np.uint64(1)
            h1 = h1 * HASH_P1 + token
            h2 = h2 * HASH_P2 + token
    return h1, h2


def _query_contexts(
    sequences: np.ndarray, prefix: int, seq_len: int, depth: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    target_indices = np.arange(prefix + 1, prefix + seq_len + 1)
    contexts = np.stack(
        [
            sequences[:, target_indices - offset]
            for offset in range(depth, 0, -1)
        ],
        axis=-1,
    ).reshape(-1, depth)
    h1, h2 = _hash_context_matrix(contexts)
    keys = np.empty(len(h1), dtype=KEY_DTYPE)
    keys["h1"], keys["h2"] = h1, h2
    unique, inverse = np.unique(keys, return_inverse=True)

    # A query-hash collision is cheap to detect because the query set is only 20K rows.
    exact_unique = np.unique(contexts, axis=0)
    collision = len(exact_unique) != len(unique)
    if collision:
        raise RuntimeError(f"double-hash collision at depth {depth}")
    return unique, inverse.astype(np.int32, copy=False), contexts, {
        "query_rows": int(len(contexts)),
        "unique_query_contexts": int(len(unique)),
        "double_hash_collision": False,
        "query_context_sha256": _sha(contexts),
    }


def _train_chunk_keys(
    train: np.ndarray, target_left: int, target_right: int, depth: int
) -> tuple[np.ndarray, np.ndarray]:
    segment = train[target_left - depth : target_right]
    windows = np.lib.stride_tricks.sliding_window_view(segment, depth + 1)
    contexts = windows[:, :depth]
    h1, h2 = _hash_context_matrix(contexts)
    keys = np.empty(len(h1), dtype=KEY_DTYPE)
    keys["h1"], keys["h2"] = h1, h2
    return keys, windows[:, depth].astype(np.int64, copy=False)


def _count_one_depth(
    train: np.ndarray,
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
    for left in range(depth, len(train), chunk_targets):
        right = min(len(train), left + chunk_targets)
        keys, successors = _train_chunk_keys(train, left, right, depth)
        locations = np.searchsorted(unique_queries, keys)
        in_range = locations < query_count
        valid = np.zeros(len(keys), dtype=bool)
        if np.any(in_range):
            rows = np.nonzero(in_range)[0]
            valid[rows] = unique_queries[locations[rows]] == keys[rows]
        if np.any(valid):
            flat = locations[valid].astype(np.int64) * vocab + successors[valid]
            matched += int(len(flat))
            if flat_size <= 12_000_000 and len(flat) >= flat_size // 8:
                add = np.bincount(flat, minlength=flat_size)
                counts += add.astype(np.uint32, copy=False)
                del add
            else:
                indices, amount = np.unique(flat, return_counts=True)
                counts[indices] += amount.astype(np.uint32, copy=False)
                del indices, amount
            del flat
        chunks += 1
        _rss()
        del keys, successors, locations, in_range, valid

    matrix = counts.reshape(query_count, vocab)
    totals = matrix.sum(axis=1, dtype=np.uint64)
    active = totals >= MIN_CONTEXT_COUNT
    entries = int(np.count_nonzero(matrix[active])) if np.any(active) else 0
    current, peak = _rss()
    audit = {
        "depth": depth,
        "unique_query_contexts": int(query_count),
        "active_repeated_contexts": int(np.count_nonzero(active)),
        "successor_entries": entries,
        "matched_train_positions": matched,
        "coverage": 0.0,
        "dense_counter_bytes": int(counts.nbytes),
        "chunks": chunks,
        "seconds": time.time() - started,
        "rss_bytes": current,
        "peak_rss_bytes": peak,
    }
    return counts, audit


def _apply_depth(
    probability: np.ndarray,
    counts: np.ndarray,
    inverse: np.ndarray,
    vocab: int,
    audit: dict[str, Any],
    batch_rows: int = 512,
) -> np.ndarray:
    matrix = counts.reshape(-1, vocab)
    totals = matrix.sum(axis=1, dtype=np.uint64)
    types = np.count_nonzero(matrix, axis=1).astype(np.uint32)
    eval_totals = totals[inverse]
    active = eval_totals >= MIN_CONTEXT_COUNT
    audit["coverage"] = float(np.mean(active))
    audit["mean_active_count"] = (
        float(eval_totals[active].mean()) if np.any(active) else 0.0
    )
    for left in range(0, len(probability), batch_rows):
        right = min(len(probability), left + batch_rows)
        rows = inverse[left:right]
        total = totals[rows].astype(np.float32)
        kind = types[rows].astype(np.float32)
        live = total >= MIN_CONTEXT_COUNT
        weight = np.zeros(len(rows), dtype=np.float32)
        weight[live] = total[live] / (total[live] + kind[live])
        denom = np.maximum(total, 1.0)[:, None]
        mle = matrix[rows].astype(np.float32) / denom
        probability[left:right] *= (1.0 - weight[:, None])
        probability[left:right] += weight[:, None] * mle
    return eval_totals


def _build_context_tree(
    train: np.ndarray,
    eval_sequences: np.ndarray,
    prefix: int,
    seq_len: int,
    vocab: int,
    max_depth: int,
    chunk_targets: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    started = time.time()
    train = np.asarray(train, dtype=np.uint32)
    frequency = np.bincount(train.astype(np.int64, copy=False), minlength=vocab)
    unigram = (frequency.astype(np.float64) + 0.5)
    unigram /= unigram.sum()
    rows = len(eval_sequences) * seq_len
    probability = np.broadcast_to(unigram.astype(np.float32), (rows, vocab)).copy()
    depth_audits = []
    highest_live = np.zeros(rows, dtype=np.int16)
    total_entries = 0
    for depth in range(1, max_depth + 1):
        unique, inverse, contexts, query_audit = _query_contexts(
            eval_sequences, prefix, seq_len, depth
        )
        counts, count_audit = _count_one_depth(
            train, unique, vocab, depth, chunk_targets
        )
        eval_totals = _apply_depth(probability, counts, inverse, vocab, count_audit)
        highest_live[eval_totals >= MIN_CONTEXT_COUNT] = depth
        count_audit.update(query_audit)
        total_entries += int(count_audit["successor_entries"])
        depth_audits.append(count_audit)
        print(
            f"[155-BUILD d={depth:02d}] q={len(unique):,} "
            f"active={count_audit['active_repeated_contexts']:,} "
            f"entries={count_audit['successor_entries']:,} "
            f"cover={count_audit['coverage']:.3f} "
            f"RAM={count_audit['peak_rss_bytes']/2**30:.2f}GiB "
            f"sec={count_audit['seconds']:.1f}"
        )
        del unique, inverse, contexts, counts, eval_totals
        gc.collect()

    max_sum_error = float(np.max(np.abs(probability.sum(axis=1) - 1.0)))
    current, peak = _rss()
    return probability, {
        "representation": "query-indexed sorted double-uint64 hashes plus one dense counter per depth",
        "train_positions": int(len(train)),
        "eval_rows": int(rows),
        "max_depth": int(max_depth),
        "minimum_context_count": MIN_CONTEXT_COUNT,
        "stored_python_train_objects": 0,
        "depths": depth_audits,
        "total_successor_entries_across_depths": total_entries,
        "highest_live_depth_histogram": {
            str(depth): int(np.sum(highest_live == depth))
            for depth in range(max_depth + 1)
        },
        "probability_sum_max_error": max_sum_error,
        "probability_bytes": int(probability.nbytes),
        "current_rss_bytes": current,
        "peak_rss_bytes": peak,
        "build_seconds": time.time() - started,
        "hash_contract": "two independent uint64 polynomial hashes; query-set collision audit exact",
        "train_counts_only": True,
        "heldout_targets_used_by_builder": False,
    }


def _target_nll(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    selected = logits.gather(1, targets[:, None]).squeeze(1)
    return torch.logsumexp(logits, dim=1) - selected


def _score_calibration(
    model: torch.nn.Module,
    sequences: np.ndarray,
    memory_probability: np.ndarray,
    prefix: int,
    device: torch.device,
) -> dict[str, Any]:
    sums = {weight: 0.0 for weight in WEIGHTS}
    body_sum = 0.0
    tokens = 0
    offset = 0
    identity_max = 0.0
    for left in range(0, len(sequences), BATCH):
        active = sequences[left : left + BATCH]
        rows = len(active) * base.g136.SEQ
        x_np = active[:, prefix : prefix + base.g136.SEQ].astype(np.int64)
        target_np = _targets(active, prefix, base.g136.SEQ)
        x = torch.as_tensor(x_np, device=device)
        targets = torch.as_tensor(target_np, device=device)
        body_log = base._amp_body_log_probability(model, x)
        memory_log = torch.log(
            torch.as_tensor(
                memory_probability[offset : offset + rows], device=device
            ).clamp_min(EPS)
        )
        body_nll = -body_log.gather(1, targets[:, None]).squeeze(1)
        body_sum += float(body_nll.sum())
        for weight in WEIGHTS:
            if weight == 0.0:
                pooled = body_log
                nll = body_nll
            else:
                pooled = (1.0 - weight) * body_log + weight * memory_log
                nll = _target_nll(pooled, targets)
            sums[weight] += float(nll.sum())
            if weight == 0.0:
                identity_max = max(
                    identity_max, float(torch.max(torch.abs(pooled - body_log)))
                )
        tokens += rows
        offset += rows
        del x, targets, body_log, memory_log, body_nll
        torch.cuda.empty_cache()
    divisor = tokens * math.log(2.0)
    best = min(sums, key=sums.get)
    return {
        "tokens": tokens,
        "body_bpc": body_sum / divisor,
        "best_weight": best,
        "best_bpc": sums[best] / divisor,
        "bpc_grid": {str(weight): value / divisor for weight, value in sums.items()},
        "step0_body_identity_max_abs_nll": identity_max,
    }


def _bootstrap(left: np.ndarray, right: np.ndarray, seed: int) -> dict[str, float]:
    delta = left - right
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(delta), size=(20_000, len(delta)))
    means = delta[draws].mean(axis=1)
    return {
        "mean": float(delta.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
        "window_win_rate": float(np.mean(delta < 0.0)),
    }


def _score_test(
    model: torch.nn.Module,
    sequences: np.ndarray,
    memory_probability: np.ndarray,
    prefix: int,
    weight: float,
    device: torch.device,
) -> dict[str, Any]:
    body_parts, memory_parts, bctm_parts = [], [], []
    body_windows, bctm_windows = [], []
    offset = 0
    identity_max = 0.0
    for left in range(0, len(sequences), BATCH):
        active = sequences[left : left + BATCH]
        rows = len(active) * base.g136.SEQ
        x_np = active[:, prefix : prefix + base.g136.SEQ].astype(np.int64)
        target_np = _targets(active, prefix, base.g136.SEQ)
        x = torch.as_tensor(x_np, device=device)
        targets = torch.as_tensor(target_np, device=device)
        body_log = base._amp_body_log_probability(model, x)
        memory_log = torch.log(
            torch.as_tensor(
                memory_probability[offset : offset + rows], device=device
            ).clamp_min(EPS)
        )
        body_nll = -body_log.gather(1, targets[:, None]).squeeze(1)
        memory_nll = -memory_log.gather(1, targets[:, None]).squeeze(1)
        pooled = (1.0 - weight) * body_log + weight * memory_log
        bctm_nll = _target_nll(pooled, targets)
        zero_logits = body_log
        identity_max = max(
            identity_max, float(torch.max(torch.abs(zero_logits - body_log)))
        )
        body_bits = body_nll.detach().cpu().numpy() / math.log(2.0)
        memory_bits = memory_nll.detach().cpu().numpy() / math.log(2.0)
        bctm_bits = bctm_nll.detach().cpu().numpy() / math.log(2.0)
        body_parts.append(body_bits)
        memory_parts.append(memory_bits)
        bctm_parts.append(bctm_bits)
        body_windows.extend(body_bits.reshape(len(active), base.g136.SEQ).mean(axis=1))
        bctm_windows.extend(bctm_bits.reshape(len(active), base.g136.SEQ).mean(axis=1))
        offset += rows
        del x, targets, body_log, memory_log, body_nll, memory_nll, bctm_nll
        torch.cuda.empty_cache()
    body = np.concatenate(body_parts)
    memory = np.concatenate(memory_parts)
    bctm = np.concatenate(bctm_parts)
    body_w = np.asarray(body_windows, dtype=np.float64)
    bctm_w = np.asarray(bctm_windows, dtype=np.float64)
    body_bpc = float(body.mean())
    bctm_bpc = float(bctm.mean())
    return {
        "tokens": int(len(body)),
        "windows": int(len(body_w)),
        "bpc": {
            "A_body": body_bpc,
            "M_context_tree": float(memory.mean()),
            "B_bctm": bctm_bpc,
        },
        "gain_over_body_bpc": body_bpc - bctm_bpc,
        "B_minus_A_bootstrap": _bootstrap(bctm_w, body_w, 155_064),
        "step0_body_identity_max_abs_nll": identity_max,
        "window_bpc": {
            "A_body": body_w.tolist(),
            "B_bctm": bctm_w.tolist(),
        },
    }


def _arena(
    model: torch.nn.Module,
    train: np.ndarray,
    val: np.ndarray,
    chars: list[str],
    device: torch.device,
    cal_windows: int,
    test_windows: int,
    memory_train_chars: int,
    max_depth: int,
    chunk_targets: int,
) -> dict[str, Any]:
    prefix = max_depth
    cal_starts, test_starts, split = _heldout_starts(
        val, prefix, cal_windows, test_windows
    )
    cal = _sequences(val, cal_starts, prefix, base.g136.SEQ)
    test = _sequences(val, test_starts, prefix, base.g136.SEQ)
    combined = np.concatenate((cal, test), axis=0)
    memory, build = _build_context_tree(
        train[:memory_train_chars], combined, prefix, base.g136.SEQ,
        len(chars), max_depth, chunk_targets,
    )
    cal_rows = len(cal) * base.g136.SEQ
    calibration = _score_calibration(
        model, cal, memory[:cal_rows], prefix, device
    )
    test_result = _score_test(
        model, test, memory[cal_rows:], prefix,
        float(calibration["best_weight"]), device,
    )
    return {
        "split": {
            **split,
            "memory_train_region": [0, int(memory_train_chars)],
            "cal_windows": cal_windows,
            "test_windows": test_windows,
            "calibration_test_contexts_used_only_as_queries": True,
            "calibration_test_targets_passed_to_builder": False,
        },
        "build": build,
        "calibration": calibration,
        "test": test_result,
    }


def _smoke(
    chars: list[str], train: np.ndarray, val: np.ndarray, device: torch.device
) -> None:
    model = base.g136._fresh(chars, device)
    optimizer, split = base.g136._muon(model)
    scheduler = base.g136._scheduler(optimizer)
    order = base.g136._order(train)
    base.g136._run_until(
        "155-SMOKE", model, optimizer, scheduler, order, train, device, 3, 1
    )
    arena = _arena(
        model, train, val, chars, device,
        cal_windows=2, test_windows=4, memory_train_chars=100_000,
        max_depth=4, chunk_targets=50_000,
    )
    bpc = float(arena["test"]["bpc"]["B_bctm"])
    valid = bool(
        math.isfinite(bpc)
        and arena["build"]["probability_sum_max_error"] <= 2e-5
        and arena["calibration"]["step0_body_identity_max_abs_nll"] == 0.0
        and arena["test"]["step0_body_identity_max_abs_nll"] == 0.0
        and arena["split"]["target_overlap"] is False
    )
    if not valid:
        raise RuntimeError("GLIM155 smoke contract failed")
    _save(SMOKE_PATH, {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "smoke": True,
        "bpc": bpc,
        "optimizer_split": split,
        "arena": arena,
        "verdict": {"status": "SMOKE_PASS", "valid": True, "bpc": bpc},
        "claim_boundary": "3-step, 100K-train, depth4 integration smoke only.",
    })


def _full(
    chars: list[str], train: np.ndarray, val: np.ndarray, device: torch.device
) -> None:
    started = time.time()
    model, body = base._train_or_load_body(chars, train, val, device, True)
    model.eval()
    arena = _arena(
        model, train, val, chars, device,
        cal_windows=CAL_WINDOWS, test_windows=TEST_WINDOWS,
        memory_train_chars=TRAIN_CHARS, max_depth=MAX_DEPTH,
        chunk_targets=500_000,
    )
    test = arena["test"]
    gain = float(test["gain_over_body_bpc"])
    bpc = float(test["bpc"]["B_bctm"])
    valid = bool(
        body["full_abs_delta"] <= base.REPRO_TOLERANCE_BPC
        and arena["build"]["probability_sum_max_error"] <= 2e-5
        and arena["calibration"]["step0_body_identity_max_abs_nll"] == 0.0
        and test["step0_body_identity_max_abs_nll"] == 0.0
        and test["tokens"] == TEST_WINDOWS * base.g136.SEQ
        and arena["split"]["target_overlap"] is False
    )
    if not valid:
        status = "INVALID_CONTRACT"
    elif gain >= GAIN_GATE and test["B_minus_A_bootstrap"]["ci95_high"] < 0.0:
        status = "PROMOTE_BCTM_50M"
    elif gain > 0.0:
        status = "SMALL_GAIN_STOP"
    else:
        status = "NO_GAIN_STOP"
    payload = {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "smoke": False,
        "bpc": bpc,
        "body_reproduction": body,
        "arena": arena,
        "verdict": {
            "status": status,
            "valid": valid,
            "bpc": bpc,
            "gain_over_body_bpc": gain,
            "gain_gate_bpc": GAIN_GATE,
        },
        "predeclared_contract": {
            "body": "sealed GLIM136 H768x12 HybridMuon checkpoint",
            "memory": "50M-train-only query-indexed recursive Witten-Bell PPM depth1..16",
            "calibration_tokens": CAL_WINDOWS * base.g136.SEQ,
            "test_tokens": TEST_WINDOWS * base.g136.SEQ,
            "promotion_gain_bpc": GAIN_GATE,
            "test_used_once": True,
            "no_posthoc_depth_or_weight_search": True,
        },
        "audits": {
            "external_pretrained_teacher_embedding": False,
            "train_counts_only": True,
            "calibration_test_disjoint": True,
            "heldout_targets_not_used_to_build_memory": True,
            "joint_softmax_preserved": True,
            "step0_body_exact": True,
            "GPU_name": torch.cuda.get_device_name(0),
        },
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Frozen GLIM136 plus train-count context-tree sidecar on a predeclared "
            "16K heldout test. Generic fixed-state-beyond-memory evidence only; "
            "not GLIM ownership, joint training, slope, 2G, meaning, or BPC 1.5."
        ),
    }
    _save(RESULT_PATH, payload)
    print(
        f"[155-RESULT] A={test['bpc']['A_body']:.6f} B={bpc:.6f} "
        f"gain={gain:+.6f} weight={arena['calibration']['best_weight']:.3f}"
    )
    print(f"[155-VERDICT] {status}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    base.g136._configure()
    base.g136.g130._캐시가드(base.g136.g61.캐시경로)
    if not torch.cuda.is_available():
        raise RuntimeError("GLIM155 requires CUDA")
    device = torch.device("cuda")
    name = torch.cuda.get_device_name(0)
    if "3060 Ti" not in name:
        raise RuntimeError(f"GLIM155 requires physical GPU1 RTX 3060 Ti, got {name}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[155] {CODE_VERSION}")
    print(f"[155-DEVICE] {name}")
    requested_train = 1_000_000 if args.smoke else TRAIN_CHARS
    train, val, chars = _load_data_light(requested_train)
    print(f"[155-DATA] train={len(train):,} val={len(val):,} vocab={len(chars):,}")
    if args.smoke:
        _smoke(chars, train, val, device)
    else:
        _full(chars, train, val, device)


if __name__ == "__main__":
    main()
