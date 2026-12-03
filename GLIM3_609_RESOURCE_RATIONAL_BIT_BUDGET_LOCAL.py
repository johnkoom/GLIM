#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Frozen GLIM3-101 learned bit-budget probe with matched random controls."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_601_BINARY_NEXT_CONCEPT_COLAB as glim


CODE_VERSION = "GLIM3_609_RESOURCE_RATIONAL_BIT_BUDGET_V1"
SEED = 609_101
TRAIN_END = 45_000_000
VAL_START = 45_000_000
VAL_END = 50_000_000


def force_device(name):
    device = torch.device(name)
    glim.DEVICE = device
    glim.USE_AMP = device.type == "cuda"
    glim.USE_SCALER = False
    return device


def load_model(checkpoint):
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
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, payload["char2idx"]


def discover_corpus(value):
    for path in (
        Path(value),
        Path(r"D:\COPURS_말뭉치\korean_corpus.txt"),
        Path(r"C:\Users\kenlu\OneDrive\바탕 화면\korean_corpus.txt"),
    ):
        if path.is_file():
            return path
    raise FileNotFoundError("korean_corpus.txt not found")


def read_ids(corpus, char2idx):
    required = VAL_END + 512
    with corpus.open("r", encoding="utf-8", errors="ignore") as handle:
        text = handle.read(required)
    return np.fromiter(
        (char2idx.get(ch, 0) for ch in text), dtype=np.int32, count=len(text)
    )


def make_starts(begin, end, windows, seq_len, salt):
    rng = np.random.default_rng(SEED + salt)
    return np.sort(rng.integers(begin, end - seq_len - 1, size=windows, dtype=np.int64))


@torch.inference_mode()
def collect_states(model, ids, starts, seq_len, batch_size, device):
    states_out = []
    targets_out = []
    offsets = np.arange(seq_len + 1, dtype=np.int64)
    for left in range(0, len(starts), batch_size):
        active = starts[left:left + batch_size]
        seq = ids[active[:, None] + offsets[None, :]]
        x = torch.as_tensor(seq[:, :-1], dtype=torch.long, device=device)
        y = torch.as_tensor(seq[:, 1:], dtype=torch.long, device=device)
        _, states = model(x, return_states=True)
        states_out.append(states.reshape(-1, states.size(-1)).float())
        targets_out.append(y.reshape(-1))
        print(f"[609-COLLECT] {min(left + batch_size, len(starts))}/{len(starts)} windows")
    return torch.cat(states_out), torch.cat(targets_out)


def score(model, states, mask=None, keep_fraction=1.0):
    if mask is None:
        return model.score_states(states)
    prototypes, frame_bias = model.output_register()
    scaled = states * mask / keep_fraction
    logits = torch.matmul(scaled, prototypes.transpose(0, 1))
    logits = logits / glim.power_of_two_divisor(model.dim)
    return logits + frame_bias + model.output_mask.to(logits.dtype)


@torch.inference_mode()
def metrics(model, states, targets, mask=None, keep_fraction=1.0, chunk=128):
    total_nll = 0.0
    correct = 0
    count = 0
    for left in range(0, len(states), chunk):
        logits = score(model, states[left:left + chunk], mask, keep_fraction)
        y = targets[left:left + chunk]
        total_nll += float(F.cross_entropy(logits.float(), y, reduction="sum"))
        correct += int((logits.argmax(-1) == y).sum())
        count += len(y)
    return {
        "bpc": total_nll / max(count, 1) / math.log(2.0),
        "top1": correct / max(count, 1),
    }


def learn_mask(model, states, targets, keep_fraction, steps, batch_size, device):
    keep = max(1, int(round(model.dim * keep_fraction)))
    mask_logits = torch.zeros(model.dim, device=device, requires_grad=True)
    # Break the deterministic top-k tie without imposing a preferred bit order.
    generator = torch.Generator(device=device).manual_seed(SEED + keep)
    with torch.no_grad():
        mask_logits.add_(torch.rand(model.dim, generator=generator, device=device) * 1e-3)
    optimizer = torch.optim.Adam([mask_logits], lr=0.15)
    sample_rng = np.random.default_rng(SEED + 2 * keep)
    for step in range(1, steps + 1):
        indices = sample_rng.integers(0, len(states), size=batch_size)
        index = torch.as_tensor(indices, dtype=torch.long, device=device)
        hard = torch.zeros_like(mask_logits)
        hard[torch.topk(mask_logits, keep).indices] = 1.0
        soft = torch.sigmoid(mask_logits)
        mask = hard + soft - soft.detach()
        logits = score(model, states[index], mask, keep_fraction)
        loss = F.cross_entropy(logits.float(), targets[index])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 20 == 0 or step == steps:
            print(f"[609-MASK] step={step}/{steps} loss={float(loss):.4f}")
    learned = torch.zeros_like(mask_logits)
    learned[torch.topk(mask_logits.detach(), keep).indices] = 1.0
    return learned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--windows", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--mask-steps", type=int, default=60)
    parser.add_argument("--mask-batch", type=int, default=16)
    parser.add_argument("--keep", type=float, default=0.5)
    parser.add_argument("--random-controls", type=int, default=5)
    parser.add_argument("--output", default="GLIM3_609_RESOURCE_RATIONAL_BIT_BUDGET.json")
    args = parser.parse_args()
    if not 0.0 < args.keep <= 1.0:
        raise ValueError("--keep must be in (0, 1]")
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = force_device(args.device)
    corpus = discover_corpus(args.corpus)
    print(f"[609] device={device} keep={args.keep:.3f} corpus={corpus}")
    model, char2idx = load_model(args.checkpoint)
    ids = read_ids(corpus, char2idx)
    train_starts = make_starts(0, TRAIN_END, args.windows, args.seq_len, 1)
    test_starts = make_starts(VAL_START, VAL_END, args.windows, args.seq_len, 2)
    train_states, train_targets = collect_states(
        model, ids, train_starts, args.seq_len, args.batch_size, device
    )
    test_states, test_targets = collect_states(
        model, ids, test_starts, args.seq_len, args.batch_size, device
    )
    baseline = metrics(model, test_states, test_targets)
    learned_mask = learn_mask(
        model, train_states, train_targets, args.keep,
        args.mask_steps, args.mask_batch, device,
    )
    learned = metrics(model, test_states, test_targets, learned_mask, args.keep)
    keep_bits = int(learned_mask.sum())
    random_results = []
    random_generator = torch.Generator(device=device).manual_seed(SEED + 999)
    for _ in range(args.random_controls):
        permutation = torch.randperm(model.dim, generator=random_generator, device=device)
        random_mask = torch.zeros(model.dim, device=device)
        random_mask[permutation[:keep_bits]] = 1.0
        random_results.append(metrics(model, test_states, test_targets, random_mask, args.keep))
    random_bpcs = [item["bpc"] for item in random_results]
    summary = {
        "baseline": baseline,
        "learned": learned,
        "random_mean_bpc": float(np.mean(random_bpcs)),
        "random_best_bpc": float(np.min(random_bpcs)),
        "gain_vs_full": baseline["bpc"] - learned["bpc"],
        "gain_vs_random_mean": float(np.mean(random_bpcs)) - learned["bpc"],
        "keep_fraction": args.keep,
        "keep_bits": keep_bits,
    }
    performance_gate = summary["gain_vs_full"] >= 0.01
    compression_gate = (
        learned["bpc"] <= baseline["bpc"] + 0.03
        and summary["gain_vs_random_mean"] >= 0.03
    )
    result = {
        "code_version": CODE_VERSION,
        "summary": summary,
        "random_controls": random_results,
        "gates": {
            "performance_gain_ge_001": performance_gate,
            "compression_signal": compression_gate,
        },
        "verdict": (
            "GLIM3_609_PERFORMANCE_SIGNAL" if performance_gate else
            "GLIM3_609_COMPRESSION_ONLY" if compression_gate else
            "GLIM3_609_NO_SIGNAL"
        ),
        "claim_boundary": "Frozen output-path bit selection probe; no language training claim.",
    }
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[609-SUMMARY] " + json.dumps(summary, ensure_ascii=False))
    print(f"[609-VERDICT] {result['verdict']}")
    print(f"[609-SAVE] {args.output}")


if __name__ == "__main__":
    main()
