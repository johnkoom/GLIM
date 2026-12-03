#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Role-bound GLIM-address pattern completion with matched shuffled control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import GLIM3_611_HIPPOCAMPAL_EXACT_CHUNK_MEMORY_LOCAL as mem
import GLIM3_612_HIPPOCAMPAL_101_HYBRID_ARENA_LOCAL as arena


CODE_VERSION = "GLIM3_616_GLIM_ROLE_BOUND_PATTERN_COMPLETION_V1"
SEED = 616_101
FRAME_BITS = 58
FRAME_MASK = np.uint64((1 << FRAME_BITS) - 1)
ROTATIONS = (0, 7, 19, 31)


def rotate58(values, shift):
    if shift == 0:
        return values
    return ((values << np.uint64(shift)) | (values >> np.uint64(FRAME_BITS - shift))) & FRAME_MASK


def pack_frames(frame_table):
    bits = (frame_table.detach().cpu().numpy() >= 0.5).astype(np.uint64)
    weights = np.left_shift(np.uint64(1), np.arange(FRAME_BITS, dtype=np.uint64))
    return (bits * weights[None, :]).sum(1, dtype=np.uint64)


def matched_shuffle(packed, train_ids, char2idx):
    counts = np.bincount(train_ids.astype(np.int64), minlength=len(packed))
    idx2char = {index: char for char, index in char2idx.items()}
    groups = {}
    for index in range(len(packed)):
        char = idx2char.get(index, "")
        hangul = bool(char and "가" <= char <= "힣")
        frequency_bin = int(np.floor(np.log2(int(counts[index]) + 1)))
        groups.setdefault((hangul, frequency_bin), []).append(index)
    rng = np.random.default_rng(SEED + 99)
    shuffled = packed.copy()
    for indices in groups.values():
        if len(indices) < 2:
            continue
        source = np.asarray(indices, dtype=np.int64)
        destination = source.copy()
        rng.shuffle(destination)
        shuffled[source] = packed[destination]
    return shuffled


def context_buckets(ids, packed, bucket_bits):
    width = len(ids) - 4
    fingerprint = np.zeros(width, dtype=np.uint64)
    for offset, shift in enumerate(ROTATIONS):
        fingerprint ^= rotate58(packed[ids[offset:offset + width].astype(np.int64)], shift)
    return fingerprint & np.uint64((1 << bucket_bits) - 1)


def build_pattern_table(train_ids, packed, vocab, bucket_bits):
    buckets = context_buckets(train_ids, packed, bucket_bits)
    targets = train_ids[4:]
    pair = buckets * np.uint64(vocab) + targets
    pair_unique, pair_count = np.unique(pair, return_counts=True)
    pair_count = pair_count.astype(np.uint32, copy=False)
    contexts = pair_unique // np.uint64(vocab)
    context_unique, first, types = np.unique(
        contexts, return_index=True, return_counts=True
    )
    totals = np.add.reduceat(pair_count.astype(np.uint64), first)
    bytes_used = int(
        pair_unique.nbytes + pair_count.nbytes + context_unique.nbytes
        + totals.nbytes + types.nbytes
    )
    return {
        "pair_unique": pair_unique,
        "pair_count": pair_count,
        "context_unique": context_unique,
        "totals": totals,
        "types": types.astype(np.uint32, copy=False),
        "bytes": bytes_used,
    }


def pattern_probability(
    base_probability, table, sequences, prefix, seq_len,
    packed, vocab, bucket_bits,
):
    target_indices = np.arange(prefix + 1, prefix + seq_len + 1)
    fingerprint = np.zeros((len(sequences), seq_len), dtype=np.uint64)
    for offset, shift in enumerate(ROTATIONS):
        indices = target_indices - 4 + offset
        values = packed[sequences[:, indices].astype(np.int64)]
        fingerprint ^= rotate58(values, shift)
    bucket = fingerprint.reshape(-1) & np.uint64((1 << bucket_bits) - 1)
    target = sequences[:, target_indices].reshape(-1)
    pair = bucket * np.uint64(vocab) + target
    count, _ = mem.lookup(pair, table["pair_unique"], table["pair_count"])
    total, hit = mem.lookup(bucket, table["context_unique"], table["totals"])
    types, _ = mem.lookup(bucket, table["context_unique"], table["types"])
    weight = np.zeros_like(base_probability)
    weight[hit] = total[hit] / (total[hit] + types[hit])
    mle = np.zeros_like(base_probability)
    mle[hit] = count[hit] / total[hit]
    probability = weight * mle + (1.0 - weight) * base_probability
    return probability, float(hit.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--calibration-windows", type=int, default=16)
    parser.add_argument("--test-windows", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--bucket-bits", type=int, default=20)
    parser.add_argument("--output", default="GLIM3_616_GLIM_PATTERN_COMPLETION_MEMORY.json")
    args = parser.parse_args()
    arena.force_cpu()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    corpus = mem.discover_corpus(args.corpus)
    print(f"[616] device=cpu bucket_bits={args.bucket_bits} corpus={corpus}")
    model, char2idx, vocab = arena.load_payload_and_model(args.checkpoint)
    text = arena.read_text(corpus)
    train_ids = arena.encode(text[:arena.MEMORY_TRAIN_END], char2idx)
    exact_models = {}
    exact_bytes = 0
    for order in range(1, 6):
        exact_models[order] = mem.build_order(train_ids, order, vocab)
        exact_bytes += exact_models[order]["bytes"]
        print(f"[616-BUILD] exact_order={order} entries={len(exact_models[order]['unique']):,}")
    frame_table = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False
    )["model_state"]["frame_table"]
    packed = pack_frames(frame_table)
    shuffled = matched_shuffle(packed, train_ids, char2idx)

    calibration_starts = arena.make_starts(
        arena.CALIBRATION_START, arena.CALIBRATION_END,
        args.calibration_windows, args.seq_len, 61,
    )
    test_starts = arena.make_starts(
        arena.TEST_START, arena.TEST_END,
        args.test_windows, args.seq_len, 62,
    )
    calibration_sequences, prefix = arena.sequences_for(
        text, char2idx, calibration_starts, args.seq_len, 5
    )
    test_sequences, _ = arena.sequences_for(
        text, char2idx, test_starts, args.seq_len, 5
    )
    cal_model = arena.model_target_probability(
        model, calibration_sequences, prefix, args.seq_len, args.batch_size
    )
    test_model = arena.model_target_probability(
        model, test_sequences, prefix, args.seq_len, args.batch_size
    )
    cal_exact = arena.memory_target_probability(
        exact_models, calibration_sequences, prefix, args.seq_len, vocab, 5
    )
    test_exact = arena.memory_target_probability(
        exact_models, test_sequences, prefix, args.seq_len, vocab, 5
    )
    _, exact_weight = arena.choose_weight(cal_model, cal_exact)
    exact_hybrid = (1.0 - exact_weight) * test_model + exact_weight * test_exact

    variants = {}
    for label, address_map in (("glim", packed), ("shuffled", shuffled)):
        table = build_pattern_table(train_ids, address_map, vocab, args.bucket_bits)
        print(
            f"[616-BUILD/{label}] pairs={len(table['pair_unique']):,} "
            f"memory={table['bytes'] / 2**20:.1f}MiB"
        )
        cal_pattern, cal_hit = pattern_probability(
            cal_exact, table, calibration_sequences, prefix, args.seq_len,
            address_map, vocab, args.bucket_bits,
        )
        _, hybrid_weight = arena.choose_weight(cal_model, cal_pattern)
        test_pattern, test_hit = pattern_probability(
            test_exact, table, test_sequences, prefix, args.seq_len,
            address_map, vocab, args.bucket_bits,
        )
        hybrid = (1.0 - hybrid_weight) * test_model + hybrid_weight * test_pattern
        variants[label] = {
            "memory_bpc": arena.bpc(test_pattern),
            "hybrid_bpc": arena.bpc(hybrid),
            "hybrid_weight": hybrid_weight,
            "calibration_hit_rate": cal_hit,
            "test_hit_rate": test_hit,
            "table_bytes": table["bytes"],
        }
        del table
    del train_ids

    summary = {
        "tokens": int(len(test_model)),
        "model_101_bpc": arena.bpc(test_model),
        "exact_hybrid_bpc": arena.bpc(exact_hybrid),
        "exact_weight": exact_weight,
        "glim_pattern": variants["glim"],
        "shuffled_pattern": variants["shuffled"],
        "glim_gain_vs_exact": arena.bpc(exact_hybrid) - variants["glim"]["hybrid_bpc"],
        "glim_gain_vs_shuffled": variants["shuffled"]["hybrid_bpc"] - variants["glim"]["hybrid_bpc"],
        "exact_memory_bytes": exact_bytes,
    }
    gate = bool(
        summary["glim_gain_vs_exact"] >= 0.01
        and summary["glim_gain_vs_shuffled"] >= 0.01
    )
    result = {
        "code_version": CODE_VERSION,
        "summary": summary,
        "gate": gate,
        "verdict": "GLIM3_616_GLIM_CODE_SIGNAL" if gate else "GLIM3_616_NO_GLIM_CODE_SIGNAL",
        "claim_boundary": "Frequency-bin and Hangul-status matched shuffled-address control.",
    }
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[616-SUMMARY] " + json.dumps(summary, ensure_ascii=False))
    print(f"[616-VERDICT] {result['verdict']}")
    print(f"[616-SAVE] {args.output}")


if __name__ == "__main__":
    main()
