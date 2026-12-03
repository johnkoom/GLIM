#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 626: frozen-101 plus a GLIM phase-associative matrix memory."""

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


EXPERIMENT = "GLIM3_626_PHASE_ASSOCIATIVE_MATRIX_V1"
BASE_SEED = 626_001
FRAME_BITS = 58


def analytic_phase_table(frame_table: torch.Tensor, dimension: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compile 58-bit addresses into unit phases with a fixed DCT map."""
    index = torch.arange(FRAME_BITS, dtype=torch.float64).add_(0.5).unsqueeze(1)
    frequency = torch.arange(1, dimension + 1, dtype=torch.float64).unsqueeze(0)
    dct = math.sqrt(2.0 / FRAME_BITS) * torch.cos(math.pi * index * frequency / FRAME_BITS)
    signed = frame_table.detach().double().mul(2.0).sub(1.0)
    signed[0].zero_()
    angle = (math.pi / 2.0) * (signed @ dct)
    real = torch.cos(angle).float()
    imag = torch.sin(angle).float()
    real[0].fill_(1.0)
    imag[0].zero_()
    return real, imag


class PhaseAssociativeMatrix(nn.Module):
    """Complex outer-product memory with GLIM-addressed unitary phases."""

    def __init__(
        self,
        hidden: int,
        vocab: int,
        dimension: int,
        rank: int,
        frame_table: torch.Tensor,
        seq_len: int,
        half_life: float,
        mode: str,
    ) -> None:
        super().__init__()
        if mode not in {"complex", "separable_real"}:
            raise ValueError(f"unknown associative mode: {mode}")
        phase_real, phase_imag = analytic_phase_table(frame_table, dimension)
        self.mode = mode
        self.dimension = dimension
        self.register_buffer("phase_real", phase_real)
        self.register_buffer("phase_imag", phase_imag)
        j = torch.arange(seq_len).view(seq_len, 1)
        t = torch.arange(seq_len).view(1, seq_len)
        lag = (t - j - 1).clamp_min(0).float()
        gamma = math.exp(-math.log(2.0) / half_life)
        kernel = torch.where(j < t, torch.pow(torch.tensor(gamma), lag), torch.zeros_like(lag))
        self.register_buffer("causal_kernel", kernel)
        self.query = nn.Linear(hidden, 2 * dimension, bias=False)
        self.key = nn.Linear(hidden, 2 * dimension, bias=False)
        self.value = nn.Linear(hidden, 2 * dimension, bias=False)
        self.readout = nn.Linear(2 * dimension, rank, bias=False)
        self.context = nn.Linear(hidden, rank, bias=False)
        self.output = nn.Linear(rank, vocab, bias=False)
        self.scale = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _normalize(real: torch.Tensor, imag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        norm = torch.sqrt((real.square() + imag.square()).sum(-1, keepdim=True).clamp_min(1.0e-8))
        return real / norm, imag / norm

    def _project(self, layer: nn.Linear, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        real, imag = torch.tanh(layer(states)).chunk(2, dim=-1)
        return real, imag

    def _phase_address(
        self,
        real: torch.Tensor,
        imag: torch.Tensor,
        tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        phase_real = self.phase_real[tokens]
        phase_imag = self.phase_imag[tokens]
        if self.mode == "complex":
            addressed_real = real * phase_real - imag * phase_imag
            addressed_imag = real * phase_imag + imag * phase_real
        else:
            # Same two real degrees of freedom, same true GLIM phase coordinates,
            # but no complex rotation or cross-channel interference.
            addressed_real = real * phase_real
            addressed_imag = imag * phase_imag
        return self._normalize(addressed_real, addressed_imag)

    def associative_read(self, states: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        query_real, query_imag = self._project(self.query, states)
        key_real, key_imag = self._project(self.key, states)
        value_real, value_imag = self._project(self.value, states)
        query_real, query_imag = self._phase_address(query_real, query_imag, tokens)
        key_real, key_imag = self._phase_address(key_real, key_imag, tokens)
        kernel = self.causal_kernel[: states.shape[1], : states.shape[1]]
        inverse_sqrt = self.dimension ** -0.5

        if self.mode == "complex":
            # score[j,t] = conj(key[j]) dot query[t]
            score_real = torch.einsum("bjd,btd->bjt", key_real, query_real)
            score_real = score_real + torch.einsum("bjd,btd->bjt", key_imag, query_imag)
            score_imag = torch.einsum("bjd,btd->bjt", key_real, query_imag)
            score_imag = score_imag - torch.einsum("bjd,btd->bjt", key_imag, query_real)
            score_real = score_real * kernel * inverse_sqrt
            score_imag = score_imag * kernel * inverse_sqrt
            read_real = torch.einsum("bjd,bjt->btd", value_real, score_real)
            read_real = read_real - torch.einsum("bjd,bjt->btd", value_imag, score_imag)
            read_imag = torch.einsum("bjd,bjt->btd", value_real, score_imag)
            read_imag = read_imag + torch.einsum("bjd,bjt->btd", value_imag, score_real)
        else:
            score_real = torch.einsum("bjd,btd->bjt", key_real, query_real) * kernel * inverse_sqrt
            score_imag = torch.einsum("bjd,btd->bjt", key_imag, query_imag) * kernel * inverse_sqrt
            read_real = torch.einsum("bjd,bjt->btd", value_real, score_real)
            read_imag = torch.einsum("bjd,bjt->btd", value_imag, score_imag)
        return torch.cat((read_real, read_imag), dim=-1)

    def forward(self, states: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        retrieved = torch.tanh(self.readout(self.associative_read(states, token_ids)))
        context = torch.tanh(self.context(states))
        return self.scale * self.output(retrieved * context)


def self_test() -> dict[str, Any]:
    torch.manual_seed(BASE_SEED)
    frame = torch.zeros(7, FRAME_BITS)
    for token in range(1, 7):
        frame[token, token * 3] = 1.0
        frame[token, (token * 11 + 1) % FRAME_BITS] = 1.0
    shuffled = frame.clone()
    shuffled[1:] = frame[torch.tensor([3, 4, 5, 6, 1, 2])]
    true = PhaseAssociativeMatrix(8, 7, 6, 5, frame, 12, 8.0, "complex")
    control = PhaseAssociativeMatrix(8, 7, 6, 5, shuffled, 12, 8.0, "complex")
    real = PhaseAssociativeMatrix(8, 7, 6, 5, frame, 12, 8.0, "separable_real")
    common.copy_parameters(true, control)
    common.copy_parameters(true, real)
    states = torch.randn(2, 12, 8)
    tokens = torch.randint(1, 7, (2, 12))
    base = torch.randn(2, 12, 7)
    step0 = {
        "B": float(((base + true(states, tokens)) - base).abs().max()),
        "C": float(((base + control(states, tokens)) - base).abs().max()),
        "D": float(((base + real(states, tokens)) - base).abs().max()),
    }
    modulus_error = float((true.phase_real.square() + true.phase_imag.square() - 1.0).abs().max())
    causal_first_read = float(true.associative_read(states, tokens)[:, 0].abs().max())
    with torch.no_grad():
        true.scale.fill_(1.0)
        control.scale.fill_(1.0)
        real.scale.fill_(1.0)
    active_true = true(states, tokens)
    active_control = control(states, tokens)
    active_real = real(states, tokens)
    active_true.square().mean().backward()
    result = {
        "step0_max_errors": step0,
        "phase_modulus_max_error": modulus_error,
        "causal_first_read_max": causal_first_read,
        "true_shuffle_active_difference": float((active_true - active_control).abs().max()),
        "complex_real_active_difference": float((active_true - active_real).abs().max()),
        "query_gradient_max": float(true.query.weight.grad.abs().max()),
    }
    result["passed"] = bool(
        max(step0.values()) == 0.0
        and modulus_error < 1.0e-5
        and causal_first_read == 0.0
        and result["true_shuffle_active_difference"] > 0.0
        and result["complex_real_active_difference"] > 0.0
        and result["query_gradient_max"] > 0.0
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--output", default="GLIM3_626_PHASE_ASSOCIATIVE_MATRIX_LOCAL.json")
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
    print(f"[626] gpu={torch.cuda.get_device_name(0)} checkpoint={data.checkpoint}")
    print(f"[626] corpus={data.corpus} complex_dim={args.dimension} half_life={args.half_life}")

    hidden = int(data.train.states.shape[-1])
    torch.manual_seed(seed + 11)
    head_b = PhaseAssociativeMatrix(hidden, data.vocab, args.dimension, args.rank, data.frame_true, args.seq_len, args.half_life, "complex").to(data.device)
    head_c = PhaseAssociativeMatrix(hidden, data.vocab, args.dimension, args.rank, data.frame_shuffle, args.seq_len, args.half_life, "complex").to(data.device)
    head_d = PhaseAssociativeMatrix(hidden, data.vocab, args.dimension, args.rank, data.frame_true, args.seq_len, args.half_life, "separable_real").to(data.device)
    common.copy_parameters(head_b, head_c)
    common.copy_parameters(head_b, head_d)
    heads = {"B": head_b, "C": head_c, "D": head_d}

    initial_cal = common.evaluate(data.cal, heads, data.device, args.train_batch_windows)
    curve = common.train(data.train, heads, data.device, args.epochs, args.train_batch_windows, args.lr, seed)
    final_cal = common.evaluate(data.cal, heads, data.device, args.train_batch_windows)
    test = common.evaluate(data.test, heads, data.device, args.train_batch_windows)
    active = abs(float(head_b.scale.detach().cpu())) >= 0.01
    verdict, paired = common.adjudicate(test, seed, active)
    verdict = f"GLIM3_626_{verdict}"

    payload = {
        "experiment": EXPERIMENT,
        "question": (
            "Does a complex outer-product memory addressed by analytic phases of "
            "the true 58-bit GLIM stream beat both shuffled ownership and a matched "
            "separable-real associative matrix?"
        ),
        "verdict": verdict,
        "configuration": {
            **common.base_configuration(args, data, seed),
            "dimension": args.dimension,
            "rank": args.rank,
            "memory_half_life": args.half_life,
            "phase_compiler": "fixed orthonormal DCT of bipolar GLIM58, exp(i*pi/2*z)",
            "parameters_each": common.parameter_count(head_b),
            "controls": {"C": "frequency-matched shuffled GLIM phases", "D": "same two real degrees without complex rotation/cross interference"},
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
    print(f"[626-TEST] A={bpc['A']:.5f} B={bpc['B']:.5f} C={bpc['C']:.5f} D={bpc['D']:.5f}")
    print(f"[626-GAIN] A-B={gains['A_minus_B']:+.5f} C-B={gains['C_minus_B']:+.5f} D-B={gains['D_minus_B']:+.5f}")
    print(f"[626-FINAL] {verdict}")
    print(f"[626-SAVE] {output}")


if __name__ == "__main__":
    main()
