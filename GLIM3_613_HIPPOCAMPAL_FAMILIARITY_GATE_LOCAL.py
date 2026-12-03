#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Target-free familiarity gate for the 101 + exact-memory hybrid."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import GLIM3_611_HIPPOCAMPAL_EXACT_CHUNK_MEMORY_LOCAL as mem
import GLIM3_612_HIPPOCAMPAL_101_HYBRID_ARENA_LOCAL as arena


CODE_VERSION = "GLIM3_613_HIPPOCAMPAL_TARGET_FREE_FAMILIARITY_GATE_V1"
SEED = 613_101


def add_context_confidence_tables(models, vocab, max_order):
    for order in range(2, max_order + 1):
        table = models[order]
        contexts = table["unique"] // np.uint64(vocab)
        first = np.searchsorted(contexts, table["contexts"], side="left")
        table["top_counts"] = np.maximum.reduceat(table["counts"], first)


def memory_probability_and_features(models, sequences, prefix, seq_len, vocab, max_order):
    target_indices = np.arange(prefix + 1, prefix + seq_len + 1)
    targets = sequences[:, target_indices].reshape(-1)
    unigram = models[1]
    counts, _ = mem.lookup(targets, unigram["unique"], unigram["counts"])
    probability = (counts + 0.1) / (unigram["total"] + 0.1 * vocab)
    features = []
    for order in range(2, max_order + 1):
        code = np.zeros((len(sequences), seq_len), dtype=np.uint64)
        for delta in range(order):
            indices = target_indices - order + 1 + delta
            code *= np.uint64(vocab)
            code += sequences[:, indices]
        query = code.reshape(-1)
        context = query // np.uint64(vocab)
        table = models[order]
        ngram_count, _ = mem.lookup(query, table["unique"], table["counts"])
        total, hit = mem.lookup(context, table["contexts"], table["totals"])
        types, _ = mem.lookup(context, table["contexts"], table["types"])
        top_count, _ = mem.lookup(context, table["contexts"], table["top_counts"])
        weight = np.zeros_like(probability)
        weight[hit] = total[hit] / (total[hit] + types[hit])
        mle = np.zeros_like(probability)
        mle[hit] = ngram_count[hit] / total[hit]
        probability = weight * mle + (1.0 - weight) * probability
        # All gate features are known before the next character is revealed.
        concentration = np.zeros_like(probability)
        concentration[hit] = top_count[hit] / total[hit]
        features.extend((
            hit.astype(np.float64),
            np.log1p(total),
            np.log1p(types),
            concentration,
        ))
    return probability, np.stack(features, axis=1)


@torch.inference_mode()
def model_probability_and_features(model, sequences, prefix, seq_len, batch_size):
    probability_chunks = []
    feature_chunks = []
    for left in range(0, len(sequences), batch_size):
        active = sequences[left:left + batch_size]
        x = torch.as_tensor(active[:, prefix:prefix + seq_len], dtype=torch.long)
        y = torch.as_tensor(active[:, prefix + 1:prefix + seq_len + 1], dtype=torch.long)
        logits = model(x).float()
        log_z = torch.logsumexp(logits, dim=-1)
        log_probs = logits - log_z.unsqueeze(-1)
        target = log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1).exp()
        probs = log_probs.exp()
        top2 = torch.topk(logits, 2, dim=-1).values
        confidence = (top2[..., 0] - log_z).exp()
        margin = top2[..., 0] - top2[..., 1]
        entropy = -(probs * log_probs).sum(-1)
        probability_chunks.append(target.reshape(-1).cpu().numpy())
        feature_chunks.append(
            torch.stack((confidence, margin, entropy), dim=-1)
            .reshape(-1, 3).cpu().numpy()
        )
        print(f"[613-101] {min(left + batch_size, len(sequences))}/{len(sequences)} windows")
    return np.concatenate(probability_chunks), np.concatenate(feature_chunks)


def fit_gate(features, model_probability, memory_probability, initial_weight):
    mean = features.mean(0)
    std = features.std(0)
    std[std < 1e-6] = 1.0
    normalized = (features - mean) / std
    x = torch.as_tensor(normalized, dtype=torch.float64)
    pm = torch.as_tensor(model_probability, dtype=torch.float64)
    ph = torch.as_tensor(memory_probability, dtype=torch.float64)
    initial_weight = min(max(initial_weight, 1e-4), 1.0 - 1e-4)
    bias = math.log(initial_weight / (1.0 - initial_weight))
    theta = torch.zeros(x.size(1) + 1, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        theta[-1] = bias
    optimizer = torch.optim.Adam([theta], lr=0.03)
    for step in range(1, 801):
        weight = torch.sigmoid(x @ theta[:-1] + theta[-1])
        mixed = (1.0 - weight) * pm + weight * ph
        loss = -torch.log(mixed.clamp_min(1e-300)).mean() + 1e-4 * theta[:-1].square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (1, 200, 400, 800):
            print(f"[613-GATE] step={step} loss_bits={float(loss / math.log(2)):.5f}")
    return theta.detach().numpy(), mean, std


def apply_gate(features, theta, mean, std):
    normalized = (features - mean) / std
    logit = normalized @ theta[:-1] + theta[-1]
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--calibration-windows", type=int, default=16)
    parser.add_argument("--test-windows", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-order", type=int, default=5)
    parser.add_argument("--output", default="GLIM3_613_HIPPOCAMPAL_FAMILIARITY_GATE.json")
    args = parser.parse_args()
    arena.force_cpu()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    corpus = mem.discover_corpus(args.corpus)
    print(f"[613] device=cpu corpus={corpus}")
    model, char2idx, vocab = arena.load_payload_and_model(args.checkpoint)
    text = arena.read_text(corpus)
    models, memory_bytes = arena.build_memory(text, char2idx, vocab, args.max_order)
    add_context_confidence_tables(models, vocab, args.max_order)

    calibration_starts = arena.make_starts(
        arena.CALIBRATION_START, arena.CALIBRATION_END,
        args.calibration_windows, args.seq_len, 31,
    )
    test_starts = arena.make_starts(
        arena.TEST_START, arena.TEST_END,
        args.test_windows, args.seq_len, 32,
    )
    calibration_sequences, prefix = arena.sequences_for(
        text, char2idx, calibration_starts, args.seq_len, args.max_order
    )
    test_sequences, _ = arena.sequences_for(
        text, char2idx, test_starts, args.seq_len, args.max_order
    )
    cal_model_p, cal_model_f = model_probability_and_features(
        model, calibration_sequences, prefix, args.seq_len, args.batch_size
    )
    cal_memory_p, cal_memory_f = memory_probability_and_features(
        models, calibration_sequences, prefix, args.seq_len, vocab, args.max_order
    )
    cal_features = np.concatenate((cal_model_f, cal_memory_f), axis=1)
    _, constant_weight = arena.choose_weight(cal_model_p, cal_memory_p)
    theta, mean, std = fit_gate(
        cal_features, cal_model_p, cal_memory_p, constant_weight
    )

    test_model_p, test_model_f = model_probability_and_features(
        model, test_sequences, prefix, args.seq_len, args.batch_size
    )
    test_memory_p, test_memory_f = memory_probability_and_features(
        models, test_sequences, prefix, args.seq_len, vocab, args.max_order
    )
    test_features = np.concatenate((test_model_f, test_memory_f), axis=1)
    gated_weight = apply_gate(test_features, theta, mean, std)
    constant_p = (1.0 - constant_weight) * test_model_p + constant_weight * test_memory_p
    gated_p = (1.0 - gated_weight) * test_model_p + gated_weight * test_memory_p
    summary = {
        "tokens": int(len(test_model_p)),
        "model_101_bpc": arena.bpc(test_model_p),
        "memory_bpc": arena.bpc(test_memory_p),
        "constant_hybrid_bpc": arena.bpc(constant_p),
        "familiarity_gate_bpc": arena.bpc(gated_p),
        "constant_weight": constant_weight,
        "mean_gated_weight": float(gated_weight.mean()),
        "gain_vs_101": arena.bpc(test_model_p) - arena.bpc(gated_p),
        "gain_vs_constant": arena.bpc(constant_p) - arena.bpc(gated_p),
        "target_open_oracle_bpc": arena.bpc(np.maximum(test_model_p, test_memory_p)),
        "memory_bytes": memory_bytes,
    }
    gate = bool(summary["gain_vs_constant"] >= 0.01)
    result = {
        "code_version": CODE_VERSION,
        "summary": summary,
        "gate": gate,
        "verdict": "GLIM3_613_FAMILIARITY_GATE_SIGNAL" if gate else "GLIM3_613_NO_GATE_SIGNAL",
        "claim_boundary": "Gate inputs are target-free; packed fixed-point realization remains untested.",
    }
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[613-SUMMARY] " + json.dumps(summary, ensure_ascii=False))
    print(f"[613-VERDICT] {result['verdict']}")
    print(f"[613-SAVE] {args.output}")


if __name__ == "__main__":
    main()
