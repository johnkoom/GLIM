#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Six-character chunk-and-pass extension of the 101 hippocampal hybrid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import GLIM3_611_HIPPOCAMPAL_EXACT_CHUNK_MEMORY_LOCAL as mem
import GLIM3_612_HIPPOCAMPAL_101_HYBRID_ARENA_LOCAL as arena


CODE_VERSION = "GLIM3_614_CHUNK_AND_PASS_HASHED_SIXGRAM_V1"
SEED = 614_101
HASH_BASE = np.uint64(0x9E3779B185EBCA87)
ALPHAS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)


def hash_codes(ids, order):
    width = len(ids) - order + 1
    code = np.zeros(width, dtype=np.uint64)
    for offset in range(order):
        np.multiply(code, HASH_BASE, out=code)
        np.add(code, ids[offset:offset + width] + np.uint64(1), out=code)
    return code


def build_models(text, char2idx, vocab, max_order=5):
    train_ids = arena.encode(text[:arena.MEMORY_TRAIN_END], char2idx)
    models = {}
    total_bytes = 0
    for order in range(1, max_order + 1):
        models[order] = mem.build_order(train_ids, order, vocab)
        total_bytes += models[order]["bytes"]
        print(f"[614-BUILD] exact_order={order} entries={len(models[order]['unique']):,}")
    six = hash_codes(train_ids, 6)
    six_unique, six_counts = np.unique(six, return_counts=True)
    six_counts = six_counts.astype(np.uint32, copy=False)
    total_bytes += six_unique.nbytes + six_counts.nbytes
    print(
        f"[614-BUILD] hash_order=6 entries={len(six_unique):,} "
        f"memory={(six_unique.nbytes + six_counts.nbytes) / 2**20:.1f}MiB"
    )
    del train_ids, six
    return models, six_unique, six_counts, total_bytes


def six_probability(
    base_probability, models, six_unique, six_counts,
    sequences, prefix, seq_len, vocab, alpha,
):
    target_indices = np.arange(prefix + 1, prefix + seq_len + 1)
    six_code = np.zeros((len(sequences), seq_len), dtype=np.uint64)
    for delta in range(6):
        indices = target_indices - 5 + delta
        np.multiply(six_code, HASH_BASE, out=six_code)
        np.add(six_code, sequences[:, indices] + np.uint64(1), out=six_code)
    ngram_count, _ = mem.lookup(
        six_code.reshape(-1), six_unique, six_counts
    )
    context_code = np.zeros((len(sequences), seq_len), dtype=np.uint64)
    for delta in range(5):
        indices = target_indices - 5 + delta
        context_code *= np.uint64(vocab)
        context_code += sequences[:, indices]
    total, hit = mem.lookup(
        context_code.reshape(-1), models[5]["unique"], models[5]["counts"]
    )
    probability = base_probability.copy()
    probability[hit] = (
        ngram_count[hit] + alpha * base_probability[hit]
    ) / (total[hit] + alpha)
    return probability


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--calibration-windows", type=int, default=16)
    parser.add_argument("--test-windows", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", default="GLIM3_614_CHUNK_AND_PASS_SIXGRAM_MEMORY.json")
    args = parser.parse_args()
    arena.force_cpu()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    corpus = mem.discover_corpus(args.corpus)
    print(f"[614] device=cpu corpus={corpus}")
    model, char2idx, vocab = arena.load_payload_and_model(args.checkpoint)
    text = arena.read_text(corpus)
    models, six_unique, six_counts, memory_bytes = build_models(
        text, char2idx, vocab
    )

    calibration_starts = arena.make_starts(
        arena.CALIBRATION_START, arena.CALIBRATION_END,
        args.calibration_windows, args.seq_len, 41,
    )
    test_starts = arena.make_starts(
        arena.TEST_START, arena.TEST_END,
        args.test_windows, args.seq_len, 42,
    )
    calibration_sequences, prefix = arena.sequences_for(
        text, char2idx, calibration_starts, args.seq_len, 6
    )
    test_sequences, _ = arena.sequences_for(
        text, char2idx, test_starts, args.seq_len, 6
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
        cal_six = six_probability(
            cal_five, models, six_unique, six_counts,
            calibration_sequences, prefix, args.seq_len, vocab, alpha,
        )
        calibration_bpc, hybrid_weight = arena.choose_weight(cal_model, cal_six)
        candidates.append((calibration_bpc, alpha, hybrid_weight))
    _, alpha, six_weight = min(candidates)
    print(
        f"[614-CAL] five_weight={five_weight:.3f} "
        f"six_alpha={alpha:g} six_weight={six_weight:.3f}"
    )

    test_model = arena.model_target_probability(
        model, test_sequences, prefix, args.seq_len, args.batch_size
    )
    test_five = arena.memory_target_probability(
        models, test_sequences, prefix, args.seq_len, vocab, 5
    )
    test_six = six_probability(
        test_five, models, six_unique, six_counts,
        test_sequences, prefix, args.seq_len, vocab, alpha,
    )
    five_hybrid = (1.0 - five_weight) * test_model + five_weight * test_five
    six_hybrid = (1.0 - six_weight) * test_model + six_weight * test_six
    summary = {
        "tokens": int(len(test_model)),
        "model_101_bpc": arena.bpc(test_model),
        "five_memory_bpc": arena.bpc(test_five),
        "six_memory_bpc": arena.bpc(test_six),
        "five_hybrid_bpc": arena.bpc(five_hybrid),
        "six_hybrid_bpc": arena.bpc(six_hybrid),
        "five_weight": five_weight,
        "six_weight": six_weight,
        "six_alpha": alpha,
        "gain_vs_101": arena.bpc(test_model) - arena.bpc(six_hybrid),
        "gain_vs_five_hybrid": arena.bpc(five_hybrid) - arena.bpc(six_hybrid),
        "memory_bytes": memory_bytes,
    }
    gate = bool(summary["gain_vs_five_hybrid"] >= 0.01)
    result = {
        "code_version": CODE_VERSION,
        "summary": summary,
        "gate": gate,
        "verdict": "GLIM3_614_SIXGRAM_SIGNAL" if gate else "GLIM3_614_NO_SIXGRAM_SIGNAL",
        "claim_boundary": "64-bit hash collision probability is negligible but not formally zero.",
    }
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[614-SUMMARY] " + json.dumps(summary, ensure_ascii=False))
    print(f"[614-VERDICT] {result['verdict']}")
    print(f"[614-SAVE] {args.output}")


if __name__ == "__main__":
    main()
