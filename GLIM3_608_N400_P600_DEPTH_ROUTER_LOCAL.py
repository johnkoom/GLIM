#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-101 frozen shallow/deep discrepancy router.

The linguistic hypothesis is deliberately narrow: an early, heuristic read and
a later, integrative read may make complementary next-character errors.  This
script tests whether target-free disagreement features can route between the
two without changing the 101 core.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import GLIM3_601_BINARY_NEXT_CONCEPT_COLAB as glim


CODE_VERSION = "GLIM3_608_N400_P600_FROZEN_DEPTH_ROUTER_V1"
SEED = 608_101
TRAIN_END = 45_000_000
VAL_START = 45_000_000
VAL_END = 50_000_000


def force_device(name: str) -> torch.device:
    device = torch.device(name)
    glim.DEVICE = device
    glim.USE_AMP = device.type == "cuda"
    glim.USE_SCALER = False
    return device


def load_model(checkpoint: str):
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
    return model, payload["char2idx"]


def discover_corpus(value: str) -> Path:
    candidates = [
        Path(value),
        Path(r"D:\COPURS_말뭉치\korean_corpus.txt"),
        Path(r"C:\Users\kenlu\OneDrive\바탕 화면\korean_corpus.txt"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("korean_corpus.txt not found")


def read_ids(corpus: Path, char2idx: dict[str, int]) -> np.ndarray:
    required = VAL_END + 512
    with corpus.open("r", encoding="utf-8", errors="ignore") as handle:
        text = handle.read(required)
    if len(text) < required:
        raise RuntimeError(f"corpus too short: {len(text):,}")
    return np.fromiter(
        (char2idx.get(ch, 0) for ch in text), dtype=np.int32, count=len(text)
    )


def starts_for_region(begin: int, end: int, windows: int, seq_len: int) -> np.ndarray:
    rng = np.random.default_rng(SEED + begin)
    return np.sort(rng.integers(begin, end - seq_len - 1, size=windows, dtype=np.int64))


def make_batch(ids: np.ndarray, starts: np.ndarray, seq_len: int, device: torch.device):
    offsets = np.arange(seq_len + 1, dtype=np.int64)
    seq = ids[starts[:, None] + offsets[None, :]]
    x = torch.as_tensor(seq[:, :-1], dtype=torch.long, device=device)
    y = torch.as_tensor(seq[:, 1:], dtype=torch.long, device=device)
    return x, y


def distribution_summary(logits: torch.Tensor):
    logits = logits.float()
    log_z = torch.logsumexp(logits, dim=-1)
    log_probs = logits - log_z.unsqueeze(-1)
    probs = log_probs.exp()
    top = torch.topk(logits, 2, dim=-1)
    confidence = top.values[..., 0] - log_z
    margin = top.values[..., 0] - top.values[..., 1]
    entropy = -(probs * log_probs).sum(-1)
    return log_probs, confidence, margin, entropy, top.indices[..., 0]


@torch.inference_mode()
def collect(model, ids, starts, seq_len, batch_size, device):
    feature_chunks = []
    nll_chunks = []
    top1_chunks = []
    for left in range(0, len(starts), batch_size):
        x, y = make_batch(ids, starts[left:left + batch_size], seq_len, device)
        identity = model.encode_ids(x)
        states = identity
        early_states = None
        for index, layer in enumerate(model.context_layers, start=1):
            states = layer(states, context_mode="full")
            if index == 3:
                early_states = states
        if early_states is None:
            raise AssertionError("101 core has fewer than three layers")
        early_logits = model.score_states(early_states)
        deep_logits = model.score_states(states)
        ep, ec, em, eh, etop = distribution_summary(early_logits)
        dp, dc, dm, dh, dtop = distribution_summary(deep_logits)
        target = y.unsqueeze(-1)
        enll = -ep.gather(-1, target).squeeze(-1)
        dnll = -dp.gather(-1, target).squeeze(-1)
        eprob = ep.exp()
        dprob = dp.exp()
        kl_ed = (eprob * (ep - dp)).sum(-1)
        kl_de = (dprob * (dp - ep)).sum(-1)
        state_disagreement = (
            (early_states >= 0) != (states >= 0)
        ).float().mean(-1)
        features = torch.stack(
            (
                ec, em, eh,
                dc, dm, dh,
                (etop == dtop).float(),
                kl_ed, kl_de,
                state_disagreement,
            ),
            dim=-1,
        )
        feature_chunks.append(features.reshape(-1, features.size(-1)).cpu().numpy())
        nll_chunks.append(torch.stack((enll, dnll), dim=-1).reshape(-1, 2).cpu().numpy())
        top1_chunks.append(
            torch.stack((etop == y, dtop == y), dim=-1).reshape(-1, 2).cpu().numpy()
        )
        print(f"[608-COLLECT] {min(left + batch_size, len(starts))}/{len(starts)} windows")
    return (
        np.concatenate(feature_chunks),
        np.concatenate(nll_chunks),
        np.concatenate(top1_chunks),
    )


def bpc(nll: np.ndarray) -> float:
    return float(np.mean(nll) / math.log(2.0))


def evaluate_router(train, test):
    train_x, train_nll, _ = train
    test_x, test_nll, test_top1 = test
    train_label = (train_nll[:, 0] < train_nll[:, 1]).astype(np.int64)
    # sklearn label 1 means select the early read.
    router = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=500, random_state=SEED),
    )
    router.fit(train_x, train_label)
    early_probability = router.predict_proba(test_x)[:, 1]
    hard_choice = early_probability >= 0.5
    hard_nll = np.where(hard_choice, test_nll[:, 0], test_nll[:, 1])
    hard_correct = np.where(hard_choice, test_top1[:, 0], test_top1[:, 1])

    # Target probability of a target-free soft mixture.
    early_target = np.exp(-test_nll[:, 0])
    deep_target = np.exp(-test_nll[:, 1])
    mix_target = early_probability * early_target + (1.0 - early_probability) * deep_target
    soft_nll = -np.log(np.maximum(mix_target, 1e-30))
    half_nll = -np.log(np.maximum(0.5 * early_target + 0.5 * deep_target, 1e-30))

    true_choice = test_nll[:, 0] < test_nll[:, 1]
    majority = max(float(true_choice.mean()), 1.0 - float(true_choice.mean()))
    oracle_nll = np.minimum(test_nll[:, 0], test_nll[:, 1])
    early_bpc = bpc(test_nll[:, 0])
    deep_bpc = bpc(test_nll[:, 1])
    best_fixed = min(early_bpc, deep_bpc)
    hard_bpc = bpc(hard_nll)
    soft_bpc = bpc(soft_nll)
    half_bpc = bpc(half_nll)
    best_router = min(hard_bpc, soft_bpc)
    result = {
        "tokens": int(len(test_nll)),
        "early_bpc": early_bpc,
        "deep_bpc": deep_bpc,
        "best_fixed_bpc": best_fixed,
        "hard_router_bpc": hard_bpc,
        "soft_router_bpc": soft_bpc,
        "equal_mixture_bpc": half_bpc,
        "oracle_bpc": bpc(oracle_nll),
        "gain_vs_deep": deep_bpc - best_router,
        "gain_vs_best_fixed": best_fixed - best_router,
        "early_is_better_rate": float(true_choice.mean()),
        "router_choice_accuracy": float((hard_choice == true_choice).mean()),
        "majority_choice_accuracy": majority,
        "early_top1": float(test_top1[:, 0].mean()),
        "deep_top1": float(test_top1[:, 1].mean()),
        "hard_router_top1": float(hard_correct.mean()),
        "oracle_top1": float(np.logical_or(test_top1[:, 0], test_top1[:, 1]).mean()),
    }
    result["gate"] = bool(
        result["gain_vs_best_fixed"] >= 0.01
        and result["router_choice_accuracy"] >= result["majority_choice_accuracy"] + 0.02
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-windows", type=int, default=8)
    parser.add_argument("--test-windows", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--output", default="GLIM3_608_N400_P600_DEPTH_ROUTER.json")
    args = parser.parse_args()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = force_device(args.device)
    corpus = discover_corpus(args.corpus)
    print(f"[608] device={device} corpus={corpus}")
    model, char2idx = load_model(args.checkpoint)
    ids = read_ids(corpus, char2idx)
    train_starts = starts_for_region(0, TRAIN_END, args.train_windows, args.seq_len)
    test_starts = starts_for_region(VAL_START, VAL_END, args.test_windows, args.seq_len)
    train = collect(model, ids, train_starts, args.seq_len, args.batch_size, device)
    test = collect(model, ids, test_starts, args.seq_len, args.batch_size, device)
    metrics = evaluate_router(train, test)
    result = {
        "code_version": CODE_VERSION,
        "device": str(device),
        "train_windows": args.train_windows,
        "test_windows": args.test_windows,
        "seq_len": args.seq_len,
        "metrics": metrics,
        "verdict": "GLIM3_608_ROUTE_SIGNAL" if metrics["gate"] else "GLIM3_608_NO_ROUTE_SIGNAL",
        "claim_boundary": "Frozen routing probe only; no core training or semantic-quality claim.",
    }
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[608-METRICS] " + json.dumps(metrics, ensure_ascii=False))
    print(f"[608-VERDICT] {result['verdict']}")
    print(f"[608-SAVE] {args.output}")


if __name__ == "__main__":
    main()
