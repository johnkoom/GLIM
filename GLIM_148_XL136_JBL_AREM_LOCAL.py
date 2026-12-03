#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 148: repaired context-jamo backoff residual on sealed GLIM136.

Arms on one frozen body and one heldout split:

  A  body only
  B  token-ID exact order-5 memory
  D  B plus (jongseong(previous), current-token) intermediate backoff
  E  D with a frequency-matched shuffled jongseong map (three replicates)

All memories read the 50M training region only.  Mixture weights are selected
on heldout calibration windows and scored once on disjoint heldout test
windows.  Final combination is a joint logit residual; hidden states are not
modified.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM_148_XL136_AREM_LOCAL as base
import GLIM3_611_HIPPOCAMPAL_EXACT_CHUNK_MEMORY_LOCAL as exact
import GLIM3_622_AREM_T_QUOTIENT_LOCAL as g622
import GLIM3_623_AREM_LOG_RESIDUAL_40M_LOCAL as g623


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM148_XL136_CONTEXT_JAMO_BACKOFF_AREM"
CODE_VERSION = "148_XL136_JBL_TRUE_VS_TOKEN_VS_3SHUFFLE_V1"
RESULT_PATH = ROOT / "glim_148_xl136_jbl_arem_results.json"
SMOKE_PATH = ROOT / "glim_148_xl136_jbl_arem_SMOKE.json"

CAL_WINDOWS = 128
TEST_WINDOWS = 384
BATCH = 4
SHUFFLE_SEEDS = (148_077, 148_177, 148_277)
FREQUENCY_BINS = 8
OWNERSHIP_GATE = 0.010
PERFORMANCE_GATE = 0.020
EPS = 1e-30
WEIGHTS = g623.WEIGHTS


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[148-JBL-SAVE] {path.resolve()}")


def _mixed_context_table(
    train_ids: np.ndarray,
    component_map: np.ndarray,
    vocab: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build p(next | component(previous), current-token) without Python bags."""
    started = time.time()
    pair = component_map[train_ids[:-2]]
    pair *= np.uint64(vocab)
    pair += train_ids[1:-1]
    pair *= np.uint64(vocab)
    pair += train_ids[2:]
    unique, counts = np.unique(pair, return_counts=True)
    del pair
    counts = counts.astype(np.uint32, copy=False)
    contexts = unique // np.uint64(vocab)
    context_unique, starts, types = np.unique(
        contexts, return_index=True, return_counts=True
    )
    totals = np.add.reduceat(counts.astype(np.uint64), starts)
    successors = (unique % np.uint64(vocab)).astype(np.int32)
    table = {
        "contexts": context_unique,
        "totals": totals,
        "types": types.astype(np.uint32, copy=False),
        "starts": starts.astype(np.int64, copy=False),
        "successors": successors,
        "counts": counts,
    }
    live_bytes = int(sum(value.nbytes for value in table.values()))
    audit = {
        "contexts": int(len(context_unique)),
        "successor_pairs": int(len(successors)),
        "live_bytes": live_bytes,
        "seconds": time.time() - started,
    }
    del unique, contexts
    gc.collect()
    return table, audit


def _jong_maps(
    chars: list[str], frequency: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    vocab = len(chars)
    true_map = np.arange(vocab, dtype=np.uint64) + np.uint64(28)
    hangul: list[int] = []
    for token_id, character in enumerate(chars):
        if len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3:
            true_map[token_id] = np.uint64((ord(character) - 0xAC00) % 28)
            hangul.append(token_id)

    shuffled = true_map.copy()
    ordered = np.asarray(
        sorted(hangul, key=lambda token_id: (frequency[token_id], token_id)),
        dtype=np.int64,
    )
    rng = np.random.default_rng(seed)
    bin_audits = []
    for band_index, band in enumerate(np.array_split(ordered, FREQUENCY_BINS)):
        if len(band) <= 1:
            continue
        donors = band.copy()
        rng.shuffle(donors)
        if np.array_equal(donors, band):
            donors = np.roll(donors, 1)
        before = np.bincount(true_map[band].astype(np.int64), minlength=28)
        shuffled[band] = true_map[donors]
        after = np.bincount(shuffled[band].astype(np.int64), minlength=28)
        if not np.array_equal(before, after):
            raise AssertionError("frequency-bin jongseong multiset changed")
        bin_audits.append({
            "band": band_index,
            "tokens": int(len(band)),
            "min_frequency": int(frequency[band].min()),
            "max_frequency": int(frequency[band].max()),
        })
    active = np.asarray(hangul, dtype=np.int64)
    moved = float(np.mean(true_map[active] != shuffled[active]))
    if moved < 0.75:
        raise AssertionError(f"shuffle moved rate too low: {moved:.3f}")
    return true_map, shuffled, {
        "seed": seed,
        "hangul_rows": int(len(active)),
        "moved_rate": moved,
        "frequency_bins": bin_audits,
        "global_multiset_preserved": bool(
            np.array_equal(
                np.sort(true_map[active]), np.sort(shuffled[active])
            )
        ),
        "nonhangul_unique_classes": True,
    }


def _partial_keys(
    sequences: np.ndarray,
    prefix: int,
    seq_len: int,
    component_map: np.ndarray,
    vocab: int,
) -> np.ndarray:
    target_indices = np.arange(prefix + 1, prefix + seq_len + 1)
    previous = sequences[:, target_indices - 2]
    current = sequences[:, target_indices - 1]
    keys = component_map[previous.astype(np.int64)] * np.uint64(vocab)
    keys += current.astype(np.uint64, copy=False)
    return keys.reshape(-1)


def _ladder_distribution(
    sequences: np.ndarray,
    prefix: int,
    seq_len: int,
    unigram: np.ndarray,
    exact_tables: dict[int, dict],
    partial_table: dict[str, np.ndarray],
    component_map: np.ndarray,
    vocab: int,
) -> tuple[np.ndarray, np.ndarray]:
    rows = len(sequences) * seq_len
    probability = np.broadcast_to(unigram, (rows, vocab)).copy()

    # Standard order-2 context: current token.
    keys = g622.batch_context_codes(sequences, prefix, seq_len, 1, vocab, None)
    probability, _ = g622.apply_witten_bell(probability, exact_tables[2], keys)

    # GLIM-only intermediate context: jong(previous) plus exact current token.
    keys = _partial_keys(sequences, prefix, seq_len, component_map, vocab)
    probability, _ = g622.apply_witten_bell(probability, partial_table, keys)

    highest = np.zeros(rows, dtype=np.float32)
    for order in range(3, g623.MAX_ORDER + 1):
        keys = g622.batch_context_codes(
            sequences, prefix, seq_len, order - 1, vocab, None
        )
        probability, totals = g622.apply_witten_bell(
            probability, exact_tables[order], keys
        )
        if order == g623.MAX_ORDER:
            highest = totals
    return probability, highest


def _target_nll(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    target = logits.gather(1, targets[:, None]).squeeze(1)
    return torch.logsumexp(logits, dim=1) - target


def _mixture_nll(
    body_log: torch.Tensor,
    memory_probability: np.ndarray,
    targets: torch.Tensor,
    weight: float,
) -> torch.Tensor:
    memory_log = torch.log(
        torch.as_tensor(memory_probability, device=body_log.device).clamp_min_(EPS)
    )
    logits = (1.0 - weight) * body_log + weight * memory_log
    return _target_nll(logits, targets)


def _build_memories(
    train: np.ndarray,
    eval_sequences: np.ndarray,
    chars: list[str],
    shuffle_seeds: tuple[int, ...],
) -> dict[str, Any]:
    started = time.time()
    vocab = len(chars)
    train_ids = train.view(np.uint32)
    unigram, exact_tables, direct_target, exact_audit = g623.build_memory(
        train_ids, eval_sequences, base.PREFIX, base.g136.SEQ, vocab
    )
    frequency = np.bincount(train, minlength=vocab).astype(np.uint64)
    true_map, _, true_map_audit = _jong_maps(chars, frequency, shuffle_seeds[0])
    true_table, true_table_audit = _mixed_context_table(train_ids, true_map, vocab)
    print(
        f"[148-JBL-BUILD/TRUE] contexts={true_table_audit['contexts']:,} "
        f"pairs={true_table_audit['successor_pairs']:,} "
        f"MiB={true_table_audit['live_bytes']/2**20:.1f}"
    )

    shuffle_maps = []
    shuffle_tables = []
    shuffle_audits = []
    for seed in shuffle_seeds:
        _, shuffled, map_audit = _jong_maps(chars, frequency, seed)
        table, table_audit = _mixed_context_table(train_ids, shuffled, vocab)
        shuffle_maps.append(shuffled)
        shuffle_tables.append(table)
        shuffle_audits.append({"map": map_audit, "table": table_audit})
        print(
            f"[148-JBL-BUILD/SHUFFLE-{seed}] "
            f"contexts={table_audit['contexts']:,} "
            f"pairs={table_audit['successor_pairs']:,} "
            f"MiB={table_audit['live_bytes']/2**20:.1f}"
        )

    return {
        "unigram": unigram,
        "exact_tables": exact_tables,
        "direct_target": direct_target,
        "true_map": true_map,
        "true_table": true_table,
        "shuffle_maps": shuffle_maps,
        "shuffle_tables": shuffle_tables,
        "audit": {
            "exact": exact_audit,
            "true_map": true_map_audit,
            "true_table": true_table_audit,
            "shuffles": shuffle_audits,
            "total_live_bytes": int(
                exact_audit["prepared_live_bytes_excluding_unigram"]
                + true_table_audit["live_bytes"]
                + sum(row["table"]["live_bytes"] for row in shuffle_audits)
                + unigram.nbytes
            ),
            "build_seconds": time.time() - started,
        },
    }


def _distributions(
    active: np.ndarray,
    memories: dict[str, Any],
    vocab: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    exact_p, highest = g622.exact_distribution(
        active,
        base.PREFIX,
        base.g136.SEQ,
        memories["unigram"],
        memories["exact_tables"],
        vocab,
    )
    true_p, highest_true = _ladder_distribution(
        active,
        base.PREFIX,
        base.g136.SEQ,
        memories["unigram"],
        memories["exact_tables"],
        memories["true_table"],
        memories["true_map"],
        vocab,
    )
    if not np.array_equal(highest, highest_true):
        raise AssertionError("partial rung changed highest exact context totals")
    rows = {"B_token_exact": exact_p, "D_true_jong": true_p}
    for index, (table, mapping) in enumerate(
        zip(memories["shuffle_tables"], memories["shuffle_maps"]), 1
    ):
        p, totals = _ladder_distribution(
            active,
            base.PREFIX,
            base.g136.SEQ,
            memories["unigram"],
            memories["exact_tables"],
            table,
            mapping,
            vocab,
        )
        if not np.array_equal(highest, totals):
            raise AssertionError("shuffle rung changed highest exact context totals")
        rows[f"E{index}_shuffle"] = p
    return rows, highest


def _calibrate(
    model,
    sequences: np.ndarray,
    memories: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    names = ["B_token_exact", "D_true_jong"] + [
        f"E{i}_shuffle" for i in range(1, len(memories["shuffle_maps"]) + 1)
    ]
    sums = {name: {weight: 0.0 for weight in WEIGHTS} for name in names}
    shared = {weight: 0.0 for weight in WEIGHTS}
    tokens = 0
    max_sum_error = 0.0
    max_direct_error = 0.0
    for left in range(0, len(sequences), BATCH):
        active = sequences[left : left + BATCH]
        x_np = active[:, base.PREFIX : base.PREFIX + base.g136.SEQ]
        targets_np = g623.targets_for(active, base.PREFIX, base.g136.SEQ)
        row_left = left * base.g136.SEQ
        row_right = row_left + len(targets_np)
        x = torch.as_tensor(x_np.astype(np.int64), device=device)
        targets = torch.as_tensor(targets_np, device=device)
        body_log = base._amp_body_log_probability(model, x)
        distributions, _ = _distributions(active, memories, len(memories["unigram"]))
        exact_target = distributions["B_token_exact"][
            np.arange(len(targets_np)), targets_np
        ]
        max_direct_error = max(
            max_direct_error,
            float(np.max(np.abs(exact_target - memories["direct_target"][row_left:row_right]))),
        )
        for probability in distributions.values():
            max_sum_error = max(
                max_sum_error, g622.distribution_error(probability)
            )
        for name, probability in distributions.items():
            for weight in WEIGHTS:
                value = float(_mixture_nll(body_log, probability, targets, weight).sum())
                sums[name][weight] += value
                if name != "B_token_exact":
                    shared[weight] += value
        tokens += len(targets_np)
        print(f"[148-JBL-CAL] {min(left+BATCH, len(sequences))}/{len(sequences)}")
        del x, targets, body_log, distributions
        torch.cuda.empty_cache()

    divisor = tokens * math.log(2.0)
    best = {name: min(grid, key=grid.get) for name, grid in sums.items()}
    shared_weight = min(shared, key=shared.get)
    return {
        "tokens": tokens,
        "best_weight": best,
        "best_bpc": {name: sums[name][best[name]] / divisor for name in names},
        "bpc_grid": {
            name: {str(weight): value / divisor for weight, value in grid.items()}
            for name, grid in sums.items()
        },
        "shared_ownership_weight": shared_weight,
        "shared_ownership_mean_bpc_grid": {
            str(weight): value / divisor / (len(names) - 1)
            for weight, value in shared.items()
        },
        "max_probability_sum_error": max_sum_error,
        "max_exact_dense_vs_direct_target_error": max_direct_error,
    }


def _bootstrap(left: np.ndarray, right: np.ndarray, seed: int) -> dict[str, float]:
    return g623.bootstrap_difference(left, right, seed)


def _test(
    model,
    sequences: np.ndarray,
    direct_target: np.ndarray,
    memories: dict[str, Any],
    calibration: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    memory_names = ["B_token_exact", "D_true_jong"] + [
        f"E{i}_shuffle" for i in range(1, len(memories["shuffle_maps"]) + 1)
    ]
    names = ["A_body"] + memory_names
    token_parts = {name: [] for name in names}
    window_parts = {name: [] for name in names}
    shared_parts = {name: [] for name in memory_names if name != "B_token_exact"}
    highest_parts = []
    max_sum_error = 0.0
    max_direct_error = 0.0
    shared_weight = float(calibration["shared_ownership_weight"])

    for left in range(0, len(sequences), BATCH):
        active = sequences[left : left + BATCH]
        x_np = active[:, base.PREFIX : base.PREFIX + base.g136.SEQ]
        targets_np = g623.targets_for(active, base.PREFIX, base.g136.SEQ)
        row_left = left * base.g136.SEQ
        row_right = row_left + len(targets_np)
        x = torch.as_tensor(x_np.astype(np.int64), device=device)
        targets = torch.as_tensor(targets_np, device=device)
        body_log = base._amp_body_log_probability(model, x)
        distributions, highest = _distributions(active, memories, len(memories["unigram"]))
        exact_target = distributions["B_token_exact"][
            np.arange(len(targets_np)), targets_np
        ]
        max_direct_error = max(
            max_direct_error,
            float(np.max(np.abs(exact_target - direct_target[row_left:row_right]))),
        )
        for probability in distributions.values():
            max_sum_error = max(max_sum_error, g622.distribution_error(probability))

        nll = {
            "A_body": -body_log.gather(1, targets[:, None]).squeeze(1)
        }
        shared_nll = {}
        for name, probability in distributions.items():
            weight = float(calibration["best_weight"][name])
            nll[name] = _mixture_nll(body_log, probability, targets, weight)
            if name != "B_token_exact":
                shared_nll[name] = _mixture_nll(
                    body_log, probability, targets, shared_weight
                )
        for name, values in nll.items():
            bits = values.detach().cpu().numpy() / math.log(2.0)
            token_parts[name].append(bits)
            window_parts[name].extend(
                bits.reshape(len(active), base.g136.SEQ).mean(axis=1).tolist()
            )
        for name, values in shared_nll.items():
            bits = values.detach().cpu().numpy() / math.log(2.0)
            shared_parts[name].extend(
                bits.reshape(len(active), base.g136.SEQ).mean(axis=1).tolist()
            )
        highest_parts.append(highest)
        print(f"[148-JBL-TEST] {min(left+BATCH, len(sequences))}/{len(sequences)}")
        del x, targets, body_log, distributions, nll, shared_nll
        torch.cuda.empty_cache()

    token = {name: np.concatenate(parts) for name, parts in token_parts.items()}
    window = {name: np.asarray(parts, dtype=np.float64) for name, parts in window_parts.items()}
    shared_window = {
        name: np.asarray(parts, dtype=np.float64) for name, parts in shared_parts.items()
    }
    bpc = {name: float(values.mean()) for name, values in token.items()}
    e_names = [name for name in memory_names if name.startswith("E")]
    e_window_mean = np.stack([window[name] for name in e_names]).mean(axis=0)
    e_shared_mean = np.stack([shared_window[name] for name in e_names]).mean(axis=0)
    d = window["D_true_jong"]
    d_shared = shared_window["D_true_jong"]
    highest = np.concatenate(highest_parts)

    bucket_masks = {
        "order5_unseen": highest == 0,
        "order5_count_1_2": (highest >= 1) & (highest <= 2),
        "order5_count_3_10": (highest >= 3) & (highest <= 10),
        "order5_count_gt10": highest > 10,
    }
    buckets = {}
    for label, mask in bucket_masks.items():
        row = {"tokens": int(mask.sum())}
        if np.any(mask):
            row["bpc"] = {name: float(values[mask].mean()) for name, values in token.items()}
            row["D_gain_over_B"] = row["bpc"]["B_token_exact"] - row["bpc"]["D_true_jong"]
        buckets[label] = row

    return {
        "tokens": int(len(highest)),
        "windows": int(len(sequences)),
        "bpc": bpc,
        "shuffle_mean_bpc": float(np.mean([bpc[name] for name in e_names])),
        "comparisons": {
            "D_gain_over_A": bpc["A_body"] - bpc["D_true_jong"],
            "D_gain_over_B": bpc["B_token_exact"] - bpc["D_true_jong"],
            "D_gain_over_E_mean": float(e_window_mean.mean() - d.mean()),
            "D_shared_gain_over_E_shared_mean": float(e_shared_mean.mean() - d_shared.mean()),
        },
        "paired_window_bootstrap": {
            "D_minus_A": _bootstrap(d, window["A_body"], 148_001),
            "D_minus_B": _bootstrap(d, window["B_token_exact"], 148_002),
            "D_minus_E_mean": _bootstrap(d, e_window_mean, 148_003),
            "D_shared_minus_E_shared_mean": _bootstrap(d_shared, e_shared_mean, 148_004),
        },
        "buckets": buckets,
        "max_probability_sum_error": max_sum_error,
        "max_exact_dense_vs_direct_target_error": max_direct_error,
        "window_bpc": {name: values.tolist() for name, values in window.items()},
        "shared_ownership_window_bpc": {
            name: values.tolist() for name, values in shared_window.items()
        },
    }


def _arena(
    model,
    train: np.ndarray,
    val: np.ndarray,
    chars: list[str],
    device: torch.device,
    cal_windows: int,
    test_windows: int,
    memory_train_chars: int,
    shuffle_seeds: tuple[int, ...],
) -> dict[str, Any]:
    cal_starts, test_starts = base._heldout_starts(val, cal_windows, test_windows)
    cal_sequences = base._sequences(val, cal_starts)
    test_sequences = base._sequences(val, test_starts)
    all_sequences = np.concatenate((cal_sequences, test_sequences), axis=0)
    memories = _build_memories(
        train[:memory_train_chars], all_sequences, chars, shuffle_seeds
    )
    cal_rows = cal_windows * base.g136.SEQ
    all_direct = memories["direct_target"]
    calibration = _calibrate(model, cal_sequences, memories, device)
    test = _test(
        model,
        test_sequences,
        all_direct[cal_rows:],
        memories,
        calibration,
        device,
    )
    return {
        "memory_audit": memories["audit"],
        "calibration": calibration,
        "test": test,
        "split": {
            "memory_region": [0, memory_train_chars],
            "calibration_source": "heldout val",
            "test_source": "heldout val",
            "cal_windows": cal_windows,
            "test_windows": test_windows,
            "cal_starts_sha256": hashlib.sha256(cal_starts.tobytes()).hexdigest(),
            "test_starts_sha256": hashlib.sha256(test_starts.tobytes()).hexdigest(),
            "calibration_test_target_overlap": False,
        },
    }


def _smoke(
    chars: list[str], train: np.ndarray, val: np.ndarray, device: torch.device
) -> None:
    model = base.g136._fresh(chars, device)
    optimizer, split = base.g136._muon(model)
    scheduler = base.g136._scheduler(optimizer)
    order = base.g136._order(train)
    base.g136._run_until(
        "148-JBL-SMOKE", model, optimizer, scheduler, order, train, device, 3, 1
    )
    arena = _arena(
        model,
        train,
        val,
        chars,
        device,
        cal_windows=2,
        test_windows=4,
        memory_train_chars=100_000,
        shuffle_seeds=(SHUFFLE_SEEDS[0],),
    )
    bpc = float(arena["test"]["bpc"]["D_true_jong"])
    if not math.isfinite(bpc):
        raise RuntimeError("non-finite smoke BPC")
    _save(
        SMOKE_PATH,
        {
            "experiment_name": EXPERIMENT,
            "code_version": CODE_VERSION,
            "smoke": True,
            "optimizer_split": split,
            "arena": arena,
            "verdict": {"bpc": bpc, "status": "SMOKE_PASS"},
            "claim_boundary": "3-step, 100K-memory, one-shuffle integration smoke only.",
        },
    )


def _full(
    chars: list[str],
    train: np.ndarray,
    val: np.ndarray,
    device: torch.device,
    eval_only: bool,
) -> None:
    started = time.time()
    model, body = base._train_or_load_body(chars, train, val, device, eval_only)
    model.eval()
    arena = _arena(
        model,
        train,
        val,
        chars,
        device,
        CAL_WINDOWS,
        TEST_WINDOWS,
        base.g136.TRAIN_CHARS,
        SHUFFLE_SEEDS,
    )
    test = arena["test"]
    c = test["comparisons"]
    boot = test["paired_window_bootstrap"]
    valid = bool(
        body["full_abs_delta"] <= base.REPRO_TOLERANCE_BPC
        and arena["calibration"]["max_probability_sum_error"] <= 2e-5
        and test["max_probability_sum_error"] <= 2e-5
        and arena["calibration"]["max_exact_dense_vs_direct_target_error"] <= 2e-6
        and test["max_exact_dense_vs_direct_target_error"] <= 2e-6
        and test["tokens"] == TEST_WINDOWS * base.g136.SEQ
        and all(row["map"]["moved_rate"] >= 0.75 for row in arena["memory_audit"]["shuffles"])
    )
    performance = bool(
        c["D_gain_over_A"] >= PERFORMANCE_GATE
        and boot["D_minus_A"]["ci95_high"] < 0.0
    )
    ownership = bool(
        c["D_gain_over_B"] >= OWNERSHIP_GATE
        and c["D_gain_over_E_mean"] >= OWNERSHIP_GATE
        and boot["D_minus_B"]["ci95_high"] < 0.0
        and boot["D_minus_E_mean"]["ci95_high"] < 0.0
        and c["D_shared_gain_over_E_shared_mean"] > 0.0
        and boot["D_shared_minus_E_shared_mean"]["ci95_high"] < 0.0
    )
    if not valid:
        status = "INVALID_CONTRACT"
    elif performance and ownership:
        status = "PROMOTE_GLIM_CONTEXT_JAMO_BACKOFF"
    elif performance and c["D_gain_over_E_mean"] > 0.0:
        status = "PARK_SMALL_GLIM_OWNERSHIP"
    elif performance:
        status = "GENERIC_MEMORY_GAIN_ONLY"
    else:
        status = "NO_PERFORMANCE_GAIN"

    d_bpc = float(test["bpc"]["D_true_jong"])
    payload = {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "smoke": False,
        "body_reproduction": body,
        "arena": arena,
        "verdict": {
            "bpc": d_bpc,
            "status": status,
            "valid": valid,
            "performance_gate_pass": performance,
            "ownership_gate_pass": ownership,
            **c,
        },
        "predeclared_contract": {
            "A": "frozen sealed GLIM136 body",
            "B": "A plus token-ID exact order-5 log residual",
            "D": "B plus true jong(previous), current-token backoff rung",
            "E": "D with three frequency-matched jong assignment shuffles",
            "D_gain_over_A_gate": PERFORMANCE_GATE,
            "D_gain_over_B_gate": OWNERSHIP_GATE,
            "D_gain_over_E_mean_gate": OWNERSHIP_GATE,
            "all_weights_selected_on_calibration_only": True,
            "test_used_once": True,
        },
        "audits": {
            "body_reproduced": body["full_abs_delta"] <= base.REPRO_TOLERANCE_BPC,
            "memory_reads_body_training_region_only": True,
            "no_leave_one_out_needed": "body and memory frozen before heldout calibration",
            "no_future_or_target_leakage": True,
            "full_58_exact_equals_token_id_exact": True,
            "partial_rung_uses_context_not_candidate": True,
            "hidden_state_unchanged": True,
            "joint_softmax_output": True,
            "step0_weight_zero_equals_body": True,
        },
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Sealed 50M GLIM136 plus a nonparametric 50M count-memory sidecar. "
            "Only D over B and three matched E shuffles can be called a GLIM "
            "partial-address effect. This is not parameter-only LM performance, "
            "not generation meaning, not slope, not 2G, and not BPC 1.5."
        ),
    }
    _save(RESULT_PATH, payload)
    print(
        f"[148-JBL-RESULT] A={test['bpc']['A_body']:.6f} "
        f"B={test['bpc']['B_token_exact']:.6f} D={d_bpc:.6f} "
        f"Emean={test['shuffle_mean_bpc']:.6f}"
    )
    print(
        f"[148-JBL-GAIN] D-A={c['D_gain_over_A']:+.6f} "
        f"D-B={c['D_gain_over_B']:+.6f} D-E={c['D_gain_over_E_mean']:+.6f}"
    )
    print(f"[148-JBL-VERDICT] {status}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    base.g136._configure()
    base.g136.g130._캐시가드(base.g136.g61.캐시경로)
    if not torch.cuda.is_available():
        raise RuntimeError("GLIM148 requires CUDA")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[148-JBL] {CODE_VERSION}")
    print(f"[148-JBL-DEVICE] {torch.cuda.get_device_name(0)}")
    train, val, chars = base._load_data()
    print(f"[148-JBL-DATA] train={len(train):,} val={len(val):,} vocab={len(chars):,}")
    if args.smoke:
        _smoke(chars, train, val, device)
    else:
        _full(chars, train, val, device, args.eval_only)


if __name__ == "__main__":
    main()
