#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Korean word-boundary construction memory for the GLIM3-101 hybrid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from numba import njit

import GLIM3_611_HIPPOCAMPAL_EXACT_CHUNK_MEMORY_LOCAL as mem
import GLIM3_612_HIPPOCAMPAL_101_HYBRID_ARENA_LOCAL as arena


CODE_VERSION = "GLIM3_615_KOREAN_WORD_CONSTRUCTION_MEMORY_V1"
SEED = 615_101
HASH_BASE = np.uint64(0x9E3779B185EBCA87)
PAIR_BASE = np.uint64(0xD6E8FEB86659FD93)
LENGTH_SALT = np.uint64(0xA0761D6478BD642F)
ALPHAS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)


@njit(cache=True)
def build_chunk_keys(ids, delimiter_by_id, max_length):
    count = len(ids) - 1
    contexts = np.empty(count, dtype=np.uint64)
    pairs = np.empty(count, dtype=np.uint64)
    last_delimiter = -1
    second_delimiter = -1
    for end in range(count):
        if delimiter_by_id[int(ids[end])]:
            second_delimiter = last_delimiter
            last_delimiter = end
        start = second_delimiter + 1
        if end - start + 1 > max_length:
            start = end - max_length + 1
        value = np.uint64(0)
        for position in range(start, end + 1):
            value = value * HASH_BASE + np.uint64(ids[position] + 1)
        length = end - start + 1
        value ^= np.uint64(length) * LENGTH_SALT
        contexts[end] = value
        pairs[end] = value * PAIR_BASE + np.uint64(ids[end + 1] + 1)
    return contexts, pairs


@njit(cache=True)
def query_chunk_keys(sequences, delimiter_by_id, prefix, seq_len, max_length):
    contexts = np.empty((len(sequences), seq_len), dtype=np.uint64)
    pairs = np.empty((len(sequences), seq_len), dtype=np.uint64)
    for row in range(len(sequences)):
        for offset in range(seq_len):
            end = prefix + offset
            start_limit = max(0, end - max_length + 1)
            delimiter_count = 0
            start = start_limit
            for position in range(end, start_limit - 1, -1):
                if delimiter_by_id[int(sequences[row, position])]:
                    delimiter_count += 1
                    if delimiter_count == 2:
                        start = position + 1
                        break
            value = np.uint64(0)
            for position in range(start, end + 1):
                value = value * HASH_BASE + np.uint64(sequences[row, position] + 1)
            length = end - start + 1
            value ^= np.uint64(length) * LENGTH_SALT
            contexts[row, offset] = value
            target = sequences[row, prefix + offset + 1]
            pairs[row, offset] = value * PAIR_BASE + np.uint64(target + 1)
    return contexts, pairs


def build_models(text, char2idx, vocab, delimiter_by_id, max_length):
    train_ids = arena.encode(text[:arena.MEMORY_TRAIN_END], char2idx)
    models = {}
    total_bytes = 0
    for order in range(1, 6):
        models[order] = mem.build_order(train_ids, order, vocab)
        total_bytes += models[order]["bytes"]
        print(f"[615-BUILD] exact_order={order} entries={len(models[order]['unique']):,}")
    context_keys, pair_keys = build_chunk_keys(
        train_ids.astype(np.uint16), delimiter_by_id, max_length
    )
    context_unique, context_total = np.unique(context_keys, return_counts=True)
    pair_unique, pair_count = np.unique(pair_keys, return_counts=True)
    context_total = context_total.astype(np.uint32, copy=False)
    pair_count = pair_count.astype(np.uint32, copy=False)
    total_bytes += (
        context_unique.nbytes + context_total.nbytes
        + pair_unique.nbytes + pair_count.nbytes
    )
    print(
        f"[615-BUILD] constructions={len(context_unique):,} "
        f"continuations={len(pair_unique):,}"
    )
    del train_ids, context_keys, pair_keys
    return models, context_unique, context_total, pair_unique, pair_count, total_bytes


def construction_probability(
    base_probability, sequences, delimiter_by_id, prefix, seq_len, max_length,
    context_unique, context_total, pair_unique, pair_count, alpha,
):
    context, pair = query_chunk_keys(
        sequences.astype(np.uint16), delimiter_by_id, prefix, seq_len, max_length
    )
    total, hit = mem.lookup(context.reshape(-1), context_unique, context_total)
    count, _ = mem.lookup(pair.reshape(-1), pair_unique, pair_count)
    probability = base_probability.copy()
    probability[hit] = (
        count[hit] + alpha * base_probability[hit]
    ) / (total[hit] + alpha)
    return probability, float(hit.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--calibration-windows", type=int, default=16)
    parser.add_argument("--test-windows", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=32)
    parser.add_argument("--output", default="GLIM3_615_KOREAN_CONSTRUCTION_CHUNK_MEMORY.json")
    args = parser.parse_args()
    arena.force_cpu()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    corpus = mem.discover_corpus(args.corpus)
    print(f"[615] device=cpu corpus={corpus}")
    model, char2idx, vocab = arena.load_payload_and_model(args.checkpoint)
    text = arena.read_text(corpus)
    delimiter_by_id = np.zeros(vocab, dtype=np.bool_)
    for character in " \t\r\n":
        if character in char2idx:
            delimiter_by_id[char2idx[character]] = True
    built = build_models(text, char2idx, vocab, delimiter_by_id, args.max_length)
    models, context_unique, context_total, pair_unique, pair_count, memory_bytes = built

    calibration_starts = arena.make_starts(
        arena.CALIBRATION_START, arena.CALIBRATION_END,
        args.calibration_windows, args.seq_len, 51,
    )
    test_starts = arena.make_starts(
        arena.TEST_START, arena.TEST_END,
        args.test_windows, args.seq_len, 52,
    )
    prefix_size = args.max_length + 1
    calibration_sequences, prefix = arena.sequences_for(
        text, char2idx, calibration_starts, args.seq_len, prefix_size
    )
    test_sequences, _ = arena.sequences_for(
        text, char2idx, test_starts, args.seq_len, prefix_size
    )
    cal_model = arena.model_target_probability(
        model, calibration_sequences, prefix, args.seq_len, args.batch_size
    )
    cal_five = arena.memory_target_probability(
        models, calibration_sequences, prefix, args.seq_len, vocab, 5
    )
    _, five_weight = arena.choose_weight(cal_model, cal_five)
    candidates = []
    for alpha in ALPHAS:
        cal_chunk, _ = construction_probability(
            cal_five, calibration_sequences, delimiter_by_id, prefix,
            args.seq_len, args.max_length, context_unique, context_total,
            pair_unique, pair_count, alpha,
        )
        calibration_bpc, hybrid_weight = arena.choose_weight(cal_model, cal_chunk)
        candidates.append((calibration_bpc, alpha, hybrid_weight))
    _, alpha, chunk_weight = min(candidates)
    print(
        f"[615-CAL] five_weight={five_weight:.3f} "
        f"chunk_alpha={alpha:g} chunk_weight={chunk_weight:.3f}"
    )

    test_model = arena.model_target_probability(
        model, test_sequences, prefix, args.seq_len, args.batch_size
    )
    test_five = arena.memory_target_probability(
        models, test_sequences, prefix, args.seq_len, vocab, 5
    )
    test_chunk, hit_rate = construction_probability(
        test_five, test_sequences, delimiter_by_id, prefix,
        args.seq_len, args.max_length, context_unique, context_total,
        pair_unique, pair_count, alpha,
    )
    five_hybrid = (1.0 - five_weight) * test_model + five_weight * test_five
    chunk_hybrid = (1.0 - chunk_weight) * test_model + chunk_weight * test_chunk
    summary = {
        "tokens": int(len(test_model)),
        "model_101_bpc": arena.bpc(test_model),
        "five_memory_bpc": arena.bpc(test_five),
        "construction_memory_bpc": arena.bpc(test_chunk),
        "five_hybrid_bpc": arena.bpc(five_hybrid),
        "construction_hybrid_bpc": arena.bpc(chunk_hybrid),
        "construction_hit_rate": hit_rate,
        "five_weight": five_weight,
        "construction_weight": chunk_weight,
        "construction_alpha": alpha,
        "gain_vs_101": arena.bpc(test_model) - arena.bpc(chunk_hybrid),
        "gain_vs_five_hybrid": arena.bpc(five_hybrid) - arena.bpc(chunk_hybrid),
        "memory_bytes": memory_bytes,
    }
    gate = bool(summary["gain_vs_five_hybrid"] >= 0.01)
    result = {
        "code_version": CODE_VERSION,
        "summary": summary,
        "gate": gate,
        "verdict": "GLIM3_615_CONSTRUCTION_MEMORY_SIGNAL" if gate else "GLIM3_615_NO_CONSTRUCTION_SIGNAL",
        "claim_boundary": "Whitespace-derived construction chunks; 64-bit hash collisions are not formally zero.",
    }
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[615-SUMMARY] " + json.dumps(summary, ensure_ascii=False))
    print(f"[615-VERDICT] {result['verdict']}")
    print(f"[615-SAVE] {args.output}")


if __name__ == "__main__":
    main()
