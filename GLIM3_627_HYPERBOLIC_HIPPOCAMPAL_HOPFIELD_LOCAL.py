#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 627: frozen-101 plus a GLIM hyperbolic hippocampal Hopfield read."""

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
import torch.nn.functional as F

import GLIM3_625_627_MATH_BRAIN_COMMON as common


EXPERIMENT = "GLIM3_627_HYPERBOLIC_HIPPOCAMPAL_HOPFIELD_V1"
BASE_SEED = 627_001
FRAME_BITS = 58


def analytic_tangent_table(frame_table: torch.Tensor, dimension: int) -> torch.Tensor:
    """Project GLIM58 into a fixed, normalized tangent coordinate system."""
    bit = torch.arange(FRAME_BITS, dtype=torch.float64).add_(0.5).unsqueeze(1)
    axis = torch.arange(1, dimension + 1, dtype=torch.float64).unsqueeze(0)
    basis = math.sqrt(2.0 / FRAME_BITS) * torch.cos(math.pi * bit * axis / FRAME_BITS)
    signed = frame_table.detach().double().mul(2.0).sub(1.0)
    signed[0].zero_()
    tangent = (signed @ basis).float()
    tangent = F.normalize(tangent, dim=-1, eps=1.0e-8)
    tangent[0].zero_()
    return tangent


class HyperbolicHippocampalHopfield(nn.Module):
    """One causal Hopfield retrieval step in Lorentz or Euclidean geometry."""

    def __init__(
        self,
        hidden: int,
        vocab: int,
        dimension: int,
        rank: int,
        frame_table: torch.Tensor,
        seq_len: int,
        half_life: float,
        max_radius: float,
        mode: str,
    ) -> None:
        super().__init__()
        if mode not in {"lorentz", "euclidean"}:
            raise ValueError(f"unknown geometry: {mode}")
        self.mode = mode
        self.max_radius = float(max_radius)
        self.register_buffer("glim_tangent", analytic_tangent_table(frame_table, dimension))
        t = torch.arange(seq_len).view(seq_len, 1)
        j = torch.arange(seq_len).view(1, seq_len)
        valid = j < t
        lag = (t - j - 1).clamp_min(0).float()
        log_decay = -math.log(2.0) * lag / half_life
        self.register_buffer("causal_valid", valid)
        self.register_buffer("log_decay", log_decay)
        self.query = nn.Linear(hidden, dimension, bias=False)
        self.key = nn.Linear(hidden, dimension, bias=False)
        self.value = nn.Linear(hidden, rank, bias=False)
        self.context = nn.Linear(hidden, rank, bias=False)
        self.output = nn.Linear(rank, vocab, bias=False)
        self.glim_log_gain = nn.Parameter(torch.tensor(-0.25))
        self.temperature_raw = nn.Parameter(torch.tensor(0.0))
        self.scale = nn.Parameter(torch.zeros(()))

    def tangent_coordinates(self, states: torch.Tensor, tokens: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
        gain = F.softplus(self.glim_log_gain) + 0.1
        raw = torch.tanh(layer(states)) + gain * self.glim_tangent[tokens]
        norm = torch.linalg.vector_norm(raw, dim=-1, keepdim=True).clamp_min(1.0e-8)
        radius = self.max_radius * torch.tanh(norm / self.max_radius)
        return raw * (radius / norm)

    @staticmethod
    def lorentz_map(tangent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        radius = torch.linalg.vector_norm(tangent, dim=-1, keepdim=True).clamp_min(1.0e-8)
        temporal = torch.cosh(radius)
        spatial = torch.sinh(radius) * tangent / radius
        return temporal, spatial

    def similarity(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        temperature = F.softplus(self.temperature_raw) + 0.25
        if self.mode == "lorentz":
            query_time, query_space = self.lorentz_map(query)
            key_time, key_space = self.lorentz_map(key)
            # z[t,j] = -<q_t,k_j>_L = cosh(d_H(q_t,k_j)).
            z = torch.einsum("btd,bjd->btj", query_space, key_space)
            z = query_time * key_time.transpose(1, 2) - z
            distance = torch.acosh(z.clamp_min(1.0 + 1.0e-6))
            return -distance.square() / (2.0 * temperature.square())
        query_sq = query.square().sum(-1, keepdim=True)
        key_sq = key.square().sum(-1).unsqueeze(1)
        distance_sq = (query_sq + key_sq - 2.0 * torch.einsum("btd,bjd->btj", query, key)).clamp_min(0.0)
        return -distance_sq / (2.0 * temperature.square())

    def associative_read(self, states: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        query = self.tangent_coordinates(states, tokens, self.query)
        key = self.tangent_coordinates(states, tokens, self.key)
        steps = states.shape[1]
        valid = self.causal_valid[:steps, :steps]
        score = self.similarity(query, key) + self.log_decay[:steps, :steps]
        score = score.masked_fill(~valid, -1.0e4)
        weights = torch.softmax(score, dim=-1) * valid
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1.0e-8)
        values = torch.tanh(self.value(states))
        return torch.einsum("btj,bjr->btr", weights, values)

    def forward(self, states: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        retrieved = torch.tanh(self.associative_read(states, token_ids))
        context = torch.tanh(self.context(states))
        return self.scale * self.output(retrieved * context)


def self_test() -> dict[str, Any]:
    torch.manual_seed(BASE_SEED)
    frame = torch.zeros(7, FRAME_BITS)
    for token in range(1, 7):
        frame[token, token * 5] = 1.0
        frame[token, (token * 9 + 2) % FRAME_BITS] = 1.0
    shuffled = frame.clone()
    shuffled[1:] = frame[torch.tensor([4, 5, 6, 1, 2, 3])]
    true = HyperbolicHippocampalHopfield(8, 7, 6, 5, frame, 12, 8.0, 2.5, "lorentz")
    control = HyperbolicHippocampalHopfield(8, 7, 6, 5, shuffled, 12, 8.0, 2.5, "lorentz")
    euclidean = HyperbolicHippocampalHopfield(8, 7, 6, 5, frame, 12, 8.0, 2.5, "euclidean")
    common.copy_parameters(true, control)
    common.copy_parameters(true, euclidean)
    states = torch.randn(2, 12, 8)
    tokens = torch.randint(1, 7, (2, 12))
    base = torch.randn(2, 12, 7)
    step0 = {
        "B": float(((base + true(states, tokens)) - base).abs().max()),
        "C": float(((base + control(states, tokens)) - base).abs().max()),
        "D": float(((base + euclidean(states, tokens)) - base).abs().max()),
    }
    tangent = true.tangent_coordinates(states, tokens, true.query)
    temporal, spatial = true.lorentz_map(tangent)
    manifold_error = float((-temporal.square() + spatial.square().sum(-1, keepdim=True) + 1.0).abs().max())
    causal_first_read = float(true.associative_read(states, tokens)[:, 0].abs().max())
    with torch.no_grad():
        true.scale.fill_(1.0)
        control.scale.fill_(1.0)
        euclidean.scale.fill_(1.0)
    active_true = true(states, tokens)
    active_control = control(states, tokens)
    active_euclidean = euclidean(states, tokens)
    active_true.square().mean().backward()
    result = {
        "step0_max_errors": step0,
        "hyperboloid_constraint_max_error": manifold_error,
        "causal_first_read_max": causal_first_read,
        "true_shuffle_active_difference": float((active_true - active_control).abs().max()),
        "lorentz_euclidean_active_difference": float((active_true - active_euclidean).abs().max()),
        "query_gradient_max": float(true.query.weight.grad.abs().max()),
    }
    result["passed"] = bool(
        max(step0.values()) == 0.0
        and manifold_error < 1.0e-4
        and causal_first_read == 0.0
        and result["true_shuffle_active_difference"] > 0.0
        and result["lorentz_euclidean_active_difference"] > 0.0
        and result["query_gradient_max"] > 0.0
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--output", default="GLIM3_627_HYPERBOLIC_HIPPOCAMPAL_HOPFIELD_LOCAL.json")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--train-windows", type=int, default=512)
    parser.add_argument("--cal-windows", type=int, default=64)
    parser.add_argument("--test-windows", type=int, default=128)
    parser.add_argument("--cache-batch", type=int, default=4)
    parser.add_argument("--train-batch-windows", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--dimension", type=int, default=24)
    parser.add_argument("--rank", type=int, default=48)
    parser.add_argument("--half-life", type=float, default=64.0)
    parser.add_argument("--max-radius", type=float, default=2.5)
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

    seed = BASE_SEED + int(args.seed_offset)
    started = time.time()
    data = common.prepare_arena(args, seed)
    output = Path(args.output).resolve()
    print(f"[627] gpu={torch.cuda.get_device_name(0)} checkpoint={data.checkpoint}")
    print(f"[627] corpus={data.corpus} lorentz_dim={args.dimension} radius={args.max_radius}")

    hidden = int(data.train.states.shape[-1])
    torch.manual_seed(seed + 11)
    head_b = HyperbolicHippocampalHopfield(hidden, data.vocab, args.dimension, args.rank, data.frame_true, args.seq_len, args.half_life, args.max_radius, "lorentz").to(data.device)
    head_c = HyperbolicHippocampalHopfield(hidden, data.vocab, args.dimension, args.rank, data.frame_shuffle, args.seq_len, args.half_life, args.max_radius, "lorentz").to(data.device)
    head_d = HyperbolicHippocampalHopfield(hidden, data.vocab, args.dimension, args.rank, data.frame_true, args.seq_len, args.half_life, args.max_radius, "euclidean").to(data.device)
    common.copy_parameters(head_b, head_c)
    common.copy_parameters(head_b, head_d)
    heads = {"B": head_b, "C": head_c, "D": head_d}

    initial_cal = common.evaluate(data.cal, heads, data.device, args.train_batch_windows)
    curve = common.train(data.train, heads, data.device, args.epochs, args.train_batch_windows, args.lr, seed)
    final_cal = common.evaluate(data.cal, heads, data.device, args.train_batch_windows)
    test = common.evaluate(data.test, heads, data.device, args.train_batch_windows)
    active = abs(float(head_b.scale.detach().cpu())) >= 0.01
    verdict, paired = common.adjudicate(test, seed, active)
    verdict = f"GLIM3_627_{verdict}"

    payload = {
        "experiment": EXPERIMENT,
        "question": (
            "Does a causal Hopfield retrieval in Lorentz geometry, jointly addressed "
            "by the true GLIM58 tangent code, beat shuffled ownership and its matched "
            "Euclidean geometry limit?"
        ),
        "verdict": verdict,
        "configuration": {
            **common.base_configuration(args, data, seed),
            "dimension": args.dimension,
            "rank": args.rank,
            "memory_half_life": args.half_life,
            "max_tangent_radius": args.max_radius,
            "curvature": -1.0,
            "parameters_each": common.parameter_count(head_b),
            "controls": {"C": "frequency-matched shuffled GLIM tangents", "D": "same true GLIM tangents with Euclidean distance"},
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
        "learned": {
            name: {
                "glim_gain": float((F.softplus(head.glim_log_gain) + 0.1).detach().cpu()),
                "temperature": float((F.softplus(head.temperature_raw) + 0.25).detach().cpu()),
            }
            for name, head in heads.items()
        },
        "elapsed_seconds": time.time() - started,
    }
    common.atomic_json(output, payload)
    bpc = test["bpc"]
    gains = test["gains"]
    print(f"[627-TEST] A={bpc['A']:.5f} B={bpc['B']:.5f} C={bpc['C']:.5f} D={bpc['D']:.5f}")
    print(f"[627-GAIN] A-B={gains['A_minus_B']:+.5f} C-B={gains['C_minus_B']:+.5f} D-B={gains['D_minus_B']:+.5f}")
    print(f"[627-FINAL] {verdict}")
    print(f"[627-SAVE] {output}")


if __name__ == "__main__":
    main()
