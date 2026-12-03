#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Probe whether frozen GLIM3-101 states forecast Korean clause closure."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import GLIM3_601_BINARY_NEXT_CONCEPT_COLAB as glim


CODE_VERSION = "GLIM3_610_KOREAN_HEAD_FINAL_CLOSURE_FROZEN101_V1"
SEED = 610_101
TRAIN_END = 45_000_000
VAL_START = 45_000_000
VAL_END = 50_000_000

# Longest suffix wins.  These are coarse closure operations, not POS tags.
ENDING_GROUPS = (
    ("POLITE", ("습니다", "입니다", "네요", "군요", "어요", "아요", "죠", "요")),
    ("CONTRAST", ("지만", "는데", "으나")),
    ("CAUSE", ("으므로", "니까", "어서", "아서")),
    ("CONDITION", ("으면", "다면", "면")),
    ("QUESTION", ("습니까", "을까", "ㄹ까", "느냐", "냐", "니", "까")),
    ("CONNECT", ("으며", "면서", "하고", "이고", "며", "고")),
    ("DECL", ("였다", "한다", "된다", "있다", "없다", "이다", "았다", "었다", "다")),
)
DELIMITERS = set(" \t\r\n.,!?;:'\"()[]{}<>·…")


def force_cpu():
    device = torch.device("cpu")
    glim.DEVICE = device
    glim.USE_AMP = False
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


def read_text_ids(corpus, char2idx):
    required = VAL_END + 512
    with corpus.open("r", encoding="utf-8", errors="ignore") as handle:
        text = handle.read(required)
    ids = np.fromiter(
        (char2idx.get(ch, 0) for ch in text), dtype=np.int32, count=len(text)
    )
    return text, ids


def make_starts(begin, end, windows, seq_len, salt):
    rng = np.random.default_rng(SEED + salt)
    return np.sort(rng.integers(begin, end - seq_len - 2, size=windows, dtype=np.int64))


def ending_class(text, absolute):
    if absolute + 1 < len(text) and text[absolute + 1] not in DELIMITERS:
        return None
    left = text[max(0, absolute - 8):absolute + 1]
    for label, endings in ENDING_GROUPS:
        if any(left.endswith(ending) for ending in endings):
            return label
    return None


@torch.inference_mode()
def collect(model, text, ids, starts, seq_len, horizon, batch_size, device):
    deep_rows = []
    input_rows = []
    labels = []
    offsets = np.arange(seq_len, dtype=np.int64)
    for left in range(0, len(starts), batch_size):
        active = starts[left:left + batch_size]
        seq = ids[active[:, None] + offsets[None, :]]
        x = torch.as_tensor(seq, dtype=torch.long, device=device)
        identity = model.encode_ids(x)
        states = identity
        for layer in model.context_layers:
            states = layer(states, context_mode="full")
        for row, start in enumerate(active.tolist()):
            for endpoint in range(horizon, seq_len):
                label = ending_class(text, start + endpoint)
                if label is None:
                    continue
                source = endpoint - horizon
                deep_rows.append(torch.where(states[row, source] >= 0, 1, -1).cpu().numpy())
                input_rows.append(torch.where(identity[row, source] >= 0, 1, -1).cpu().numpy())
                labels.append(label)
        print(f"[610-COLLECT] {min(left + batch_size, len(starts))}/{len(starts)} windows events={len(labels)}")
    return np.asarray(deep_rows), np.asarray(input_rows), np.asarray(labels)


def fitted_metrics(train_x, train_y, test_x, test_y, classes):
    model = make_pipeline(
        StandardScaler(with_mean=False),
        LogisticRegression(
            max_iter=1000,
            C=0.1,
            random_state=SEED,
        ),
    )
    model.fit(train_x, train_y)
    probability = model.predict_proba(test_x)
    prediction = model.classes_[probability.argmax(1)]
    # Align missing columns defensively for log loss.
    aligned = np.full((len(test_y), len(classes)), 1e-12, dtype=np.float64)
    class_to_col = {label: index for index, label in enumerate(classes)}
    for source_col, label in enumerate(model.classes_):
        if label in class_to_col:
            aligned[:, class_to_col[label]] = probability[:, source_col]
    aligned /= aligned.sum(1, keepdims=True)
    return {
        "accuracy": float(np.mean(prediction == test_y)),
        "balanced_accuracy": float(balanced_accuracy_score(test_y, prediction)),
        "cross_entropy_bits": float(log_loss(test_y, aligned, labels=classes) / math.log(2.0)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--windows", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--output", default="GLIM3_610_KOREAN_HEAD_FINAL_CLOSURE.json")
    args = parser.parse_args()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = force_cpu()
    corpus = discover_corpus(args.corpus)
    print(f"[610] device=cpu horizon={args.horizon} corpus={corpus}")
    model, char2idx = load_model(args.checkpoint)
    text, ids = read_text_ids(corpus, char2idx)
    train = collect(
        model, text, ids,
        make_starts(0, TRAIN_END, args.windows, args.seq_len, 1),
        args.seq_len, args.horizon, args.batch_size, device,
    )
    test = collect(
        model, text, ids,
        make_starts(VAL_START, VAL_END, args.windows, args.seq_len, 2),
        args.seq_len, args.horizon, args.batch_size, device,
    )
    train_deep, train_input, train_y = train
    test_deep, test_input, test_y = test
    shared = sorted(set(train_y.tolist()) & set(test_y.tolist()))
    if len(shared) < 2:
        raise RuntimeError(f"too few shared ending classes: {shared}")
    train_keep = np.isin(train_y, shared)
    test_keep = np.isin(test_y, shared)
    train_y = train_y[train_keep]
    test_y = test_y[test_keep]
    deep = fitted_metrics(train_deep[train_keep], train_y, test_deep[test_keep], test_y, shared)
    current = fitted_metrics(train_input[train_keep], train_y, test_input[test_keep], test_y, shared)
    values, counts = np.unique(train_y, return_counts=True)
    majority_label = values[counts.argmax()]
    majority_accuracy = float(np.mean(test_y == majority_label))
    prior = np.asarray(
        [(np.sum(train_y == label) + 1.0) / (len(train_y) + len(shared)) for label in shared],
        dtype=np.float64,
    )
    prior_probability = np.repeat(prior[None, :], len(test_y), axis=0)
    prior_ce = float(log_loss(test_y, prior_probability, labels=shared) / math.log(2.0))
    summary = {
        "train_events": int(len(train_y)),
        "test_events": int(len(test_y)),
        "classes": shared,
        "deep_state": deep,
        "current_character": current,
        "majority_accuracy": majority_accuracy,
        "unigram_prior_ce_bits": prior_ce,
        "accuracy_gain_vs_current": deep["accuracy"] - current["accuracy"],
        "accuracy_gain_vs_majority": deep["accuracy"] - majority_accuracy,
        "ce_gain_vs_current": current["cross_entropy_bits"] - deep["cross_entropy_bits"],
        "ce_gain_vs_unigram_prior": prior_ce - deep["cross_entropy_bits"],
    }
    gate = bool(
        len(test_y) >= 40
        and summary["accuracy_gain_vs_current"] >= 0.08
        and summary["ce_gain_vs_current"] >= 0.10
        and deep["accuracy"] >= majority_accuracy
        and summary["ce_gain_vs_unigram_prior"] >= 0.10
    )
    result = {
        "code_version": CODE_VERSION,
        "horizon": args.horizon,
        "summary": summary,
        "gate": gate,
        "verdict": "GLIM3_610_HEAD_FINAL_SIGNAL" if gate else "GLIM3_610_NO_HEAD_FINAL_SIGNAL",
        "claim_boundary": "Frozen linguistic probe only; ending labels are automatically derived.",
    }
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[610-SUMMARY] " + json.dumps(summary, ensure_ascii=False))
    print(f"[610-VERDICT] {result['verdict']}")
    print(f"[610-SAVE] {args.output}")


if __name__ == "__main__":
    main()
