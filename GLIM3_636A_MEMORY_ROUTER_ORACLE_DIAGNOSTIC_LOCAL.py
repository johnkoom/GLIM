#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-seed oracle diagnostic for routing GLIM3-636 memory selectively."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

import GLIM3_636_GLIM120_JAMO_PARTIAL_MEMORY_OWNERSHIP_LOCAL as g636
import GLIM_J_32_GLIM120_BODY_SWAP_LOCAL as j32


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM3_636A_MEMORY_ROUTER_ORACLE_DIAGNOSTIC_LOCAL.json"
SCALE = 40_000_000
SEQ = 512
WINDOWS = 128
SEED = 636_901


def lookup_totals(table: dict, keys: np.ndarray) -> np.ndarray:
    positions = np.searchsorted(table["contexts"], keys)
    valid = positions < len(table["contexts"])
    clipped = np.minimum(positions, max(len(table["contexts"]) - 1, 0))
    hit = valid & (table["contexts"][clipped] == keys)
    totals = np.zeros(len(keys), dtype=np.float32)
    totals[hit] = table["totals"][clipped[hit]].astype(np.float32)
    return totals


def summarize(body: np.ndarray, memory: np.ndarray) -> dict:
    oracle = np.minimum(body, memory)
    return {
        "body_bpc": float(body.mean() / math.log(2.0)),
        "memory_bpc": float(memory.mean() / math.log(2.0)),
        "oracle_bpc": float(oracle.mean() / math.log(2.0)),
        "oracle_gain_bpc": float((body.mean() - oracle.mean()) / math.log(2.0)),
        "memory_wins_token_rate": float(np.mean(memory < body)),
        "mean_gain_when_memory_wins_bits": float(
            np.mean((body[memory < body] - memory[memory < body]) / math.log(2.0))
        ),
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.time()
    device = torch.device("cuda")
    payload, checkpoint_info = j32.validate_checkpoint(g636.DEFAULT_CHECKPOINT)
    model = j32.build_model(payload, device).eval()
    chars = list(payload["chars"])
    del payload

    train_mmap = np.load(g636.DEFAULT_TRAIN_IDS, mmap_mode="r")
    val_ids = np.load(g636.DEFAULT_VAL_IDS, mmap_mode="r")
    ids = np.asarray(train_mmap[:SCALE], dtype=np.uint64)
    vocab = len(chars)
    frequency = np.bincount(ids.astype(np.int64), minlength=vocab).astype(np.int64)
    unigram = ((frequency + 0.1) / (float(SCALE) + 0.1 * vocab)).astype(np.float32)
    true_t, true_ct, _, _, _ = g636.component_maps(chars, frequency, SEED)
    exact_tables = {
        "R1": g636.build_r1(ids, vocab),
        "R2": g636.build_r2_exact(ids, vocab),
    }
    true_tables = {
        "T": g636.build_partial(ids, true_t, vocab, "R2T_true"),
        "CT": g636.build_partial(ids, true_ct, vocab, "R2CT_true"),
    }
    _, starts = g636.choose_starts(len(val_ids), SEQ, 1, WINDOWS, SEED)
    sequences = g636.make_sequences(val_ids, starts, SEQ)

    body_nll: list[np.ndarray] = []
    exact_nll: list[np.ndarray] = []
    jamo_nll: list[np.ndarray] = []
    exact_totals: list[np.ndarray] = []
    for index, sequence in enumerate(sequences):
        active = sequence[None, :]
        body_log, targets = g636.body_log_probability(model, active, device)
        memories, _ = g636.memory_distributions(
            active,
            unigram,
            exact_tables,
            true_tables,
            true_tables,
            true_t,
            true_ct,
            true_t,
            true_ct,
            vocab,
        )
        target_cpu = targets.cpu().numpy()
        body_nll.append(
            (-body_log.gather(1, targets[:, None]).squeeze(1)).cpu().numpy()
        )
        exact_nll.append(
            -np.log(memories["B_token_exact"][np.arange(SEQ), target_cpu].clip(1e-30))
        )
        jamo_nll.append(
            -np.log(memories["D_true_jamo"][np.arange(SEQ), target_cpu].clip(1e-30))
        )
        prev = active[:, :-2].reshape(-1)
        cur = active[:, 1:-1].reshape(-1)
        exact_totals.append(
            lookup_totals(exact_tables["R2"], prev * np.uint64(vocab) + cur)
        )
        if (index + 1) % 16 == 0:
            print(f"[636A] windows={index+1}/{WINDOWS}", flush=True)

    body = np.concatenate(body_nll).astype(np.float64)
    exact = np.concatenate(exact_nll).astype(np.float64)
    jamo = np.concatenate(jamo_nll).astype(np.float64)
    totals = np.concatenate(exact_totals)
    buckets = {}
    for name, mask in {
        "unseen": totals == 0,
        "count_1_2": (totals >= 1) & (totals <= 2),
        "count_3_10": (totals >= 3) & (totals <= 10),
        "count_gt_10": totals > 10,
    }.items():
        if np.any(mask):
            buckets[name] = {
                "tokens": int(mask.sum()),
                "exact": summarize(body[mask], exact[mask]),
                "jamo": summarize(body[mask], jamo[mask]),
            }

    result = {
        "experiment": "GLIM3_636A_MEMORY_ROUTER_ORACLE_DIAGNOSTIC_V1",
        "checkpoint_contract": checkpoint_info,
        "scale": SCALE,
        "seq_len": SEQ,
        "windows": WINDOWS,
        "tokens": int(len(body)),
        "exact": summarize(body, exact),
        "jamo": summarize(body, jamo),
        "exact_context_buckets": buckets,
        "claim_boundary": (
            "Target-open oracle diagnostic only. It can justify a target-free router "
            "experiment but is not a deployable result or GLIM ownership evidence."
        ),
        "elapsed_seconds": time.time() - started,
    }
    temporary = OUTPUT.with_suffix(OUTPUT.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, OUTPUT)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
