#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 625: frozen-101 plus GLIM Laplace/Post time cells.

This is a small falsification arena, not a scale claim.  The GLIM frame stream
is stored in a bank of leaky integrators (a discrete Laplace transform).  A
fixed Post-inversion operator turns those traces into age-selective time cells.
Only a final joint-logit residual is trained; the 101 body stays frozen.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

import GLIM3_625_627_MATH_BRAIN_COMMON as common


EXPERIMENT = "GLIM3_625_LAPLACE_POST_TIME_CELLS_V1"
BASE_SEED = 625_001
FRAME_BITS = 58


def post_operator(peak_lags: np.ndarray, order: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Return decay rates and a row-normalized finite-difference Post operator."""
    if order != 2:
        raise ValueError("this scout registers only the k=2 Post inverse")
    peaks = np.asarray(peak_lags, dtype=np.float64)
    if peaks.ndim != 1 or len(peaks) < 5 or np.any(peaks <= 0):
        raise ValueError("peak_lags must contain at least five positive values")
    rates = order / peaks
    identity = np.eye(len(rates), dtype=np.float64)
    derivative = np.gradient(identity, rates, axis=0, edge_order=2)
    second = derivative @ derivative
    operator = (np.diag(rates ** (order + 1)) @ second) / math.factorial(order)
    # Finite differences on a log grid have very different row scales.  L1
    # normalization preserves the age-selective shape while making the fixed
    # numerical scaffold comparable to the raw-trace control.
    norm = np.abs(operator).sum(axis=1, keepdims=True)
    operator = operator / np.maximum(norm, 1.0e-12)
    return rates.astype(np.float32), operator.astype(np.float32)


class LaplacePostTimeCells(nn.Module):
    """Context-gated output residual driven by deterministic GLIM time cells."""

    def __init__(
        self,
        hidden: int,
        vocab: int,
        rank: int,
        frame_table: torch.Tensor,
        peak_lags: np.ndarray,
        mode: str,
    ) -> None:
        super().__init__()
        if mode not in {"post", "raw"}:
            raise ValueError(f"unknown temporal mode: {mode}")
        rates, operator = post_operator(peak_lags)
        frames = frame_table.detach().float().mul(2.0).sub(1.0)
        frames[0].zero_()  # <UNK> has no registered GLIM address.
        self.mode = mode
        self.lanes = int(len(peak_lags))
        self.register_buffer("frames", frames)
        self.register_buffer("decay", torch.from_numpy(np.exp(-rates)))
        self.register_buffer("post", torch.from_numpy(operator))
        feature_dim = self.lanes * FRAME_BITS
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.context = nn.Linear(hidden, rank, bias=False)
        self.memory = nn.Linear(feature_dim, rank, bias=False)
        self.output = nn.Linear(rank, vocab, bias=False)
        self.scale = nn.Parameter(torch.zeros(()))

    def temporal_features(self, token_ids: torch.Tensor) -> torch.Tensor:
        frames = self.frames[token_ids]
        batch, steps, bits = frames.shape
        if bits != FRAME_BITS:
            raise AssertionError(f"expected {FRAME_BITS} GLIM bits, got {bits}")
        trace = frames.new_zeros(batch, self.lanes, bits)
        decay = self.decay.view(1, self.lanes, 1)
        write = 1.0 - decay
        traces = []
        for index in range(steps):
            trace = decay * trace + write * frames[:, index].unsqueeze(1)
            traces.append(trace)
        stacked = torch.stack(traces, dim=1)
        if self.mode == "post":
            stacked = torch.einsum("ij,btjf->btif", self.post, stacked)
        return stacked.reshape(batch, steps, self.lanes * bits)

    def forward(self, states: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        temporal = self.feature_norm(self.temporal_features(token_ids))
        query = torch.tanh(self.context(states))
        memory = torch.tanh(self.memory(temporal))
        return self.scale * self.output(query * memory)


def self_test() -> dict[str, Any]:
    torch.manual_seed(BASE_SEED)
    frame = torch.zeros(7, FRAME_BITS)
    for token in range(1, 7):
        frame[token, (token * 7) % FRAME_BITS] = 1.0
        frame[token, (token * 13 + 3) % FRAME_BITS] = 1.0
    shuffled = frame.clone()
    shuffled[1:] = frame[torch.tensor([2, 3, 4, 5, 6, 1])]
    peaks = np.asarray([1, 2, 4, 8, 16, 32, 64], dtype=np.float32)
    true = LaplacePostTimeCells(8, 7, 5, frame, peaks, "post")
    control = LaplacePostTimeCells(8, 7, 5, shuffled, peaks, "post")
    raw = LaplacePostTimeCells(8, 7, 5, frame, peaks, "raw")
    common.copy_parameters(true, control)
    common.copy_parameters(true, raw)
    states = torch.randn(2, 24, 8)
    tokens = torch.randint(1, 7, (2, 24))
    base = torch.randn(2, 24, 7)
    step0 = {
        "B": float(((base + true(states, tokens)) - base).abs().max()),
        "C": float(((base + control(states, tokens)) - base).abs().max()),
        "D": float(((base + raw(states, tokens)) - base).abs().max()),
    }
    with torch.no_grad():
        true.scale.fill_(1.0)
        control.scale.fill_(1.0)
        raw.scale.fill_(1.0)
    active_true = true(states, tokens)
    active_control = control(states, tokens)
    active_raw = raw(states, tokens)
    active_true.square().mean().backward()

    # An impulse must produce non-identical age profiles across Post lanes.
    impulse_tokens = torch.zeros(1, 48, dtype=torch.long)
    impulse_tokens[:, 0] = 1
    feature = true.temporal_features(impulse_tokens).view(1, 48, len(peaks), FRAME_BITS)
    tracked_bit = (1 * 7) % FRAME_BITS
    profiles = feature[0, :, :, tracked_bit].abs()
    peak_times = profiles.argmax(dim=0)
    interior_unique = int(torch.unique(peak_times[1:-1]).numel())
    result = {
        "step0_max_errors": step0,
        "true_shuffle_active_difference": float((active_true - active_control).abs().max()),
        "post_raw_active_difference": float((active_true - active_raw).abs().max()),
        "context_gradient_max": float(true.context.weight.grad.abs().max()),
        "impulse_peak_times": peak_times.tolist(),
        "impulse_interior_unique_peaks": interior_unique,
    }
    result["passed"] = bool(
        max(step0.values()) == 0.0
        and result["true_shuffle_active_difference"] > 0.0
        and result["post_raw_active_difference"] > 0.0
        and result["context_gradient_max"] > 0.0
        and interior_unique >= 3
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--output", default="GLIM3_625_LAPLACE_POST_TIME_CELLS_LOCAL.json")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--train-windows", type=int, default=512)
    parser.add_argument("--cal-windows", type=int, default=64)
    parser.add_argument("--test-windows", type=int, default=128)
    parser.add_argument("--cache-batch", type=int, default=4)
    parser.add_argument("--train-batch-windows", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--rank", type=int, default=48)
    parser.add_argument("--lanes", type=int, default=9)
    parser.add_argument("--lr", type=float, default=3.0e-3)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    audit = self_test()
    if not audit["passed"]:
        raise RuntimeError(f"self-test failed: {audit}")
    if args.self_test:
        print(json.dumps(audit, indent=2, sort_keys=True))
        return
    if args.lanes < 5:
        raise ValueError("--lanes must be at least 5 for the Post derivative")

    seed = BASE_SEED + int(args.seed_offset)
    started = time.time()
    data = common.prepare_arena(args, seed)
    output = Path(args.output).resolve()
    peaks = np.geomspace(1.0, float(args.seq_len * 2), args.lanes).astype(np.float32)
    print(f"[625] gpu={torch.cuda.get_device_name(0)} checkpoint={data.checkpoint}")
    print(f"[625] corpus={data.corpus} peaks={np.round(peaks, 2).tolist()}")

    hidden = int(data.train.states.shape[-1])
    torch.manual_seed(seed + 11)
    head_b = LaplacePostTimeCells(hidden, data.vocab, args.rank, data.frame_true, peaks, "post").to(data.device)
    head_c = LaplacePostTimeCells(hidden, data.vocab, args.rank, data.frame_shuffle, peaks, "post").to(data.device)
    head_d = LaplacePostTimeCells(hidden, data.vocab, args.rank, data.frame_true, peaks, "raw").to(data.device)
    common.copy_parameters(head_b, head_c)
    common.copy_parameters(head_b, head_d)
    heads = {"B": head_b, "C": head_c, "D": head_d}

    initial_cal = common.evaluate(data.cal, heads, data.device, args.train_batch_windows)
    curve = common.train(
        data.train,
        heads,
        data.device,
        args.epochs,
        args.train_batch_windows,
        args.lr,
        seed,
    )
    final_cal = common.evaluate(data.cal, heads, data.device, args.train_batch_windows)
    test = common.evaluate(data.test, heads, data.device, args.train_batch_windows)
    active = abs(float(head_b.scale.detach().cpu())) >= 0.01
    verdict, paired = common.adjudicate(test, seed, active)
    verdict = f"GLIM3_625_{verdict}"

    rates, operator = post_operator(peaks)
    payload = {
        "experiment": EXPERIMENT,
        "question": (
            "Does a Post-inverted Laplace history of the true 58-bit GLIM stream "
            "add age-localized predictive structure beyond both shuffled GLIM "
            "ownership and raw multiscale decay traces?"
        ),
        "verdict": verdict,
        "configuration": {
            **common.base_configuration(args, data, seed),
            "rank": args.rank,
            "lanes": args.lanes,
            "peak_lags": peaks.tolist(),
            "rates": rates.tolist(),
            "post_order": 2,
            "post_operator": operator.tolist(),
            "parameters_each": common.parameter_count(head_b),
            "controls": {"C": "frequency-matched shuffled GLIM frames", "D": "raw Laplace traces without Post inversion"},
        },
        "self_test": audit,
        "shuffle_audit": data.shuffle_audit,
        "starts_audit": data.starts_audit,
        "initial_calibration": initial_cal,
        "training_curve": curve,
        "final_calibration": final_cal,
        "test": test,
        "bootstrap": paired,
        "final_scales": {name: float(head.scale.detach().cpu()) for name, head in heads.items()},
        "elapsed_seconds": time.time() - started,
    }
    common.atomic_json(output, payload)
    bpc = test["bpc"]
    gains = test["gains"]
    print(f"[625-TEST] A={bpc['A']:.5f} B={bpc['B']:.5f} C={bpc['C']:.5f} D={bpc['D']:.5f}")
    print(f"[625-GAIN] A-B={gains['A_minus_B']:+.5f} C-B={gains['C_minus_B']:+.5f} D-B={gains['D_minus_B']:+.5f}")
    print(f"[625-FINAL] {verdict}")
    print(f"[625-SAVE] {output}")


if __name__ == "__main__":
    main()
