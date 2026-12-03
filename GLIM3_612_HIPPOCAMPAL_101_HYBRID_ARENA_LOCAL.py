#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Same-token arena: frozen GLIM3-101 vs exact-address memory vs hybrid."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import GLIM3_601_BINARY_NEXT_CONCEPT_COLAB as glim
import GLIM3_611_HIPPOCAMPAL_EXACT_CHUNK_MEMORY_LOCAL as memory


CODE_VERSION = "GLIM3_612_HIPPOCAMPAL_101_SAME_TOKEN_HYBRID_V1"
SEED = 612_101
MEMORY_TRAIN_END = 40_000_000
CALIBRATION_START = 40_000_000
CALIBRATION_END = 45_000_000
TEST_START = 45_000_000
TEST_END = 50_000_000


def force_cpu():
    glim.DEVICE = torch.device("cpu")
    glim.USE_AMP = False
    glim.USE_SCALER = False


def load_payload_and_model(checkpoint):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["model_state"]
    data = SimpleNamespace(
        frame_table=state["frame_table"].detach().float(),
        char2idx=payload["char2idx"],
    )
    model, probe = glim._build_model_101(data)
    del probe
    model.load_state_dict(state, strict=True)
    glim._set_assembly_scale_101(model, glim.ASSEMBLY_WARMUP_STEPS_101)
    model.eval()
    return model, payload["char2idx"], int(state["frame_table"].shape[0])


def read_text(corpus):
    required = TEST_END + 512
    with corpus.open("r", encoding="utf-8", errors="ignore") as handle:
        text = handle.read(required)
    if len(text) < required:
        raise RuntimeError(f"corpus too short: {len(text):,}")
    return text


def encode(segment, char2idx):
    return np.fromiter(
        (char2idx.get(ch, 0) for ch in segment),
        dtype=np.uint64,
        count=len(segment),
    )


def build_memory(text, char2idx, vocab, max_order):
    train_ids = encode(text[:MEMORY_TRAIN_END], char2idx)
    models = {}
    total_bytes = 0
    for order in range(1, max_order + 1):
        models[order] = memory.build_order(train_ids, order, vocab)
        total_bytes += models[order]["bytes"]
        print(
            f"[612-BUILD] order={order} entries={len(models[order]['unique']):,} "
            f"memory={models[order]['bytes'] / 2**20:.1f}MiB"
        )
    del train_ids
    return models, total_bytes


def make_starts(begin, end, windows, seq_len, salt):
    rng = np.random.default_rng(SEED + salt)
    return np.sort(rng.integers(begin, end - seq_len - 2, size=windows, dtype=np.int64))


def sequences_for(text, char2idx, starts, seq_len, max_order):
    prefix = max_order - 1
    rows = []
    for start in starts.tolist():
        rows.append(encode(text[start - prefix:start + seq_len + 1], char2idx))
    return np.stack(rows), prefix


def memory_target_probability(models, sequences, prefix, seq_len, vocab, max_order):
    target_indices = np.arange(prefix + 1, prefix + seq_len + 1)
    targets = sequences[:, target_indices].reshape(-1)
    unigram = models[1]
    counts, _ = memory.lookup(targets, unigram["unique"], unigram["counts"])
    alpha = 0.1
    probability = (counts + alpha) / (unigram["total"] + alpha * vocab)
    for order in range(2, max_order + 1):
        code = np.zeros((len(sequences), seq_len), dtype=np.uint64)
        for delta in range(order):
            indices = target_indices - order + 1 + delta
            code *= np.uint64(vocab)
            code += sequences[:, indices]
        query = code.reshape(-1)
        context = query // np.uint64(vocab)
        table = models[order]
        ngram_count, _ = memory.lookup(query, table["unique"], table["counts"])
        total, hit = memory.lookup(context, table["contexts"], table["totals"])
        types, _ = memory.lookup(context, table["contexts"], table["types"])
        weight = np.zeros_like(probability)
        weight[hit] = total[hit] / (total[hit] + types[hit])
        mle = np.zeros_like(probability)
        mle[hit] = ngram_count[hit] / total[hit]
        probability = weight * mle + (1.0 - weight) * probability
    return probability


@torch.inference_mode()
def model_target_probability(model, sequences, prefix, seq_len, batch_size):
    chunks = []
    for left in range(0, len(sequences), batch_size):
        active = sequences[left:left + batch_size]
        x = torch.as_tensor(
            active[:, prefix:prefix + seq_len], dtype=torch.long
        )
        y = torch.as_tensor(
            active[:, prefix + 1:prefix + seq_len + 1], dtype=torch.long
        )
        logits = model(x)
        log_probability = torch.log_softmax(logits.float(), dim=-1)
        target_log_probability = log_probability.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        chunks.append(target_log_probability.exp().reshape(-1).cpu().numpy())
        print(f"[612-101] {min(left + batch_size, len(sequences))}/{len(sequences)} windows")
    return np.concatenate(chunks)


def bpc(probability):
    return float(-np.log2(np.maximum(probability, 1e-300)).mean())


def choose_weight(model_probability, memory_probability):
    rows = []
    for weight in np.linspace(0.0, 1.0, 41):
        mixed = (1.0 - weight) * model_probability + weight * memory_probability
        rows.append((bpc(mixed), float(weight)))
    return min(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--calibration-windows", type=int, default=8)
    parser.add_argument("--test-windows", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-order", type=int, default=5)
    parser.add_argument("--output", default="GLIM3_612_HIPPOCAMPAL_101_HYBRID_ARENA.json")
    args = parser.parse_args()
    force_cpu()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    corpus = memory.discover_corpus(args.corpus)
    print(f"[612] device=cpu corpus={corpus}")
    model, char2idx, vocab = load_payload_and_model(args.checkpoint)
    text = read_text(corpus)
    models, memory_bytes = build_memory(text, char2idx, vocab, args.max_order)

    calibration_starts = make_starts(
        CALIBRATION_START, CALIBRATION_END,
        args.calibration_windows, args.seq_len, 1,
    )
    test_starts = make_starts(
        TEST_START, TEST_END, args.test_windows, args.seq_len, 2,
    )
    calibration_sequences, prefix = sequences_for(
        text, char2idx, calibration_starts, args.seq_len, args.max_order
    )
    test_sequences, _ = sequences_for(
        text, char2idx, test_starts, args.seq_len, args.max_order
    )
    calibration_model = model_target_probability(
        model, calibration_sequences, prefix, args.seq_len, args.batch_size
    )
    calibration_memory = memory_target_probability(
        models, calibration_sequences, prefix, args.seq_len, vocab, args.max_order
    )
    calibration_best_bpc, weight = choose_weight(calibration_model, calibration_memory)
    print(f"[612-CAL] weight={weight:.3f} bpc={calibration_best_bpc:.5f}")

    test_model = model_target_probability(
        model, test_sequences, prefix, args.seq_len, args.batch_size
    )
    test_memory = memory_target_probability(
        models, test_sequences, prefix, args.seq_len, vocab, args.max_order
    )
    test_hybrid = (1.0 - weight) * test_model + weight * test_memory
    summary = {
        "tokens": int(len(test_model)),
        "model_101_bpc": bpc(test_model),
        "memory_bpc": bpc(test_memory),
        "hybrid_bpc": bpc(test_hybrid),
        "calibrated_memory_weight": weight,
        "gain_vs_101": bpc(test_model) - bpc(test_hybrid),
        "memory_wins_token_rate": float(np.mean(test_memory > test_model)),
        "target_open_oracle_bpc": bpc(np.maximum(test_model, test_memory)),
        "memory_bytes": memory_bytes,
    }
    gate = bool(summary["gain_vs_101"] >= 0.03 and weight > 0.0)
    result = {
        "code_version": CODE_VERSION,
        "memory_train_region": [0, MEMORY_TRAIN_END],
        "calibration_region": [CALIBRATION_START, CALIBRATION_END],
        "test_region": [TEST_START, TEST_END],
        "summary": summary,
        "gate": gate,
        "verdict": "GLIM3_612_HYBRID_SIGNAL" if gate else "GLIM3_612_NO_HYBRID_SIGNAL",
        "claim_boundary": (
            "Same-token frozen-101 arena. The exact memory is integer-count based; "
            "packed/fixed-point inference and generation remain untested."
        ),
    }
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[612-SUMMARY] " + json.dumps(summary, ensure_ascii=False))
    print(f"[612-VERDICT] {result['verdict']}")
    print(f"[612-SAVE] {args.output}")


if __name__ == "__main__":
    main()
