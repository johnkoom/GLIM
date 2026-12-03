#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exact GLIM-address chunk memory with Witten-Bell backoff."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch


CODE_VERSION = "GLIM3_611_HIPPOCAMPAL_EXACT_CHUNK_MEMORY_V1"
REFERENCE_101_BPC = 3.58365
VAL_START = 45_000_000
VAL_END = 50_000_000


def discover_corpus(value):
    for path in (
        Path(value),
        Path(r"D:\COPURS_말뭉치\korean_corpus.txt"),
        Path(r"C:\Users\kenlu\OneDrive\바탕 화면\korean_corpus.txt"),
    ):
        if path.is_file():
            return path
    raise FileNotFoundError("korean_corpus.txt not found")


def load_ids(corpus, checkpoint, train_chars, eval_chars, max_order):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    char2idx = payload["char2idx"]
    vocab = int(payload["model_state"]["frame_table"].shape[0])
    required = VAL_START + eval_chars + max_order
    with corpus.open("r", encoding="utf-8", errors="ignore") as handle:
        text = handle.read(required)
    if len(text) < required:
        raise RuntimeError(f"corpus too short: {len(text):,}")
    train_text = text[:train_chars]
    eval_left = VAL_START - max_order + 1
    eval_text = text[eval_left:VAL_START + eval_chars]
    train_ids = np.fromiter(
        (char2idx.get(ch, 0) for ch in train_text),
        dtype=np.uint64,
        count=len(train_text),
    )
    eval_ids = np.fromiter(
        (char2idx.get(ch, 0) for ch in eval_text),
        dtype=np.uint64,
        count=len(eval_text),
    )
    return train_ids, eval_ids, vocab


def ngram_codes(ids, order, vocab):
    width = len(ids) - order + 1
    code = np.zeros(width, dtype=np.uint64)
    base = np.uint64(vocab)
    for offset in range(order):
        code *= base
        code += ids[offset:offset + width]
    return code


def build_order(ids, order, vocab):
    codes = ngram_codes(ids, order, vocab)
    unique, counts = np.unique(codes, return_counts=True)
    counts = counts.astype(np.uint32, copy=False)
    if order == 1:
        return {
            "unique": unique,
            "counts": counts,
            "total": int(counts.sum()),
            "bytes": int(unique.nbytes + counts.nbytes),
        }
    contexts = unique // np.uint64(vocab)
    context_unique, first, types = np.unique(
        contexts, return_index=True, return_counts=True
    )
    totals = np.add.reduceat(counts.astype(np.uint64), first)
    return {
        "unique": unique,
        "counts": counts,
        "contexts": context_unique,
        "totals": totals,
        "types": types.astype(np.uint32, copy=False),
        "bytes": int(
            unique.nbytes + counts.nbytes + context_unique.nbytes
            + totals.nbytes + types.nbytes
        ),
    }


def lookup(keys, unique, values):
    positions = np.searchsorted(unique, keys)
    valid = positions < len(unique)
    clipped = np.minimum(positions, max(len(unique) - 1, 0))
    found = valid & (unique[clipped] == keys)
    output = np.zeros(len(keys), dtype=np.float64)
    output[found] = values[clipped[found]]
    return output, found


def score_orders(models, eval_ids, vocab, max_order, eval_chars):
    offset = max_order - 1
    target = eval_ids[offset:offset + eval_chars]
    unigram = models[1]
    count, _ = lookup(target, unigram["unique"], unigram["counts"])
    alpha = 0.1
    probability = (count + alpha) / (unigram["total"] + alpha * vocab)
    results = {
        "1": {
            "bpc": float(-np.log2(np.maximum(probability, 1e-300)).mean()),
            "context_hit_rate": 1.0,
        }
    }
    for order in range(2, max_order + 1):
        begin = offset - order + 1
        window = eval_ids[begin:begin + eval_chars + order - 1]
        query = ngram_codes(window, order, vocab)
        context = query // np.uint64(vocab)
        model = models[order]
        ngram_count, _ = lookup(query, model["unique"], model["counts"])
        total, context_hit = lookup(context, model["contexts"], model["totals"])
        types, _ = lookup(context, model["contexts"], model["types"])
        weight = np.zeros(eval_chars, dtype=np.float64)
        weight[context_hit] = total[context_hit] / (
            total[context_hit] + types[context_hit]
        )
        mle = np.zeros(eval_chars, dtype=np.float64)
        mle[context_hit] = ngram_count[context_hit] / total[context_hit]
        probability = weight * mle + (1.0 - weight) * probability
        results[str(order)] = {
            "bpc": float(-np.log2(np.maximum(probability, 1e-300)).mean()),
            "context_hit_rate": float(context_hit.mean()),
            "target_ngram_hit_rate": float((ngram_count > 0).mean()),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--train-chars", type=int, default=5_000_000)
    parser.add_argument("--eval-chars", type=int, default=200_000)
    parser.add_argument("--max-order", type=int, default=5)
    parser.add_argument("--output", default="GLIM3_611_HIPPOCAMPAL_EXACT_CHUNK_MEMORY.json")
    args = parser.parse_args()
    if not 1 <= args.max_order <= 5:
        raise ValueError("exact uint64 address supports max order 5")
    if not 1_000 <= args.train_chars <= 45_000_000:
        raise ValueError("train chars out of range")
    corpus = discover_corpus(args.corpus)
    print(f"[611] corpus={corpus} train={args.train_chars:,} eval={args.eval_chars:,}")
    train_ids, eval_ids, vocab = load_ids(
        corpus, args.checkpoint, args.train_chars, args.eval_chars, args.max_order
    )
    models = {}
    total_bytes = 0
    for order in range(1, args.max_order + 1):
        models[order] = build_order(train_ids, order, vocab)
        total_bytes += models[order]["bytes"]
        print(
            f"[611-BUILD] order={order} entries={len(models[order]['unique']):,} "
            f"memory={models[order]['bytes'] / 2**20:.1f}MiB"
        )
    scores = score_orders(models, eval_ids, vocab, args.max_order, args.eval_chars)
    best_order = min(scores, key=lambda key: scores[key]["bpc"])
    best_bpc = scores[best_order]["bpc"]
    result = {
        "code_version": CODE_VERSION,
        "train_chars": args.train_chars,
        "eval_chars": args.eval_chars,
        "vocab": vocab,
        "scores": scores,
        "best_order": int(best_order),
        "best_bpc": best_bpc,
        "memory_bytes": total_bytes,
        "reference_101_bpc": REFERENCE_101_BPC,
        "reference_gain": REFERENCE_101_BPC - best_bpc,
        "verdict": (
            "GLIM3_611_EXACT_MEMORY_PERFORMANCE_SIGNAL"
            if best_bpc <= REFERENCE_101_BPC - 0.05
            else "GLIM3_611_NO_PERFORMANCE_SIGNAL"
        ),
        "claim_boundary": (
            "Standalone exact-address language memory on a 5M scout; comparison "
            "to 101 is directional until evaluated on the identical window list."
        ),
    }
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[611-SCORES] " + json.dumps(scores, ensure_ascii=False))
    print(f"[611-VERDICT] {result['verdict']} best={best_bpc:.5f} order={best_order}")
    print(f"[611-SAVE] {args.output}")


if __name__ == "__main__":
    main()
