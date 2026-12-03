#!/usr/bin/env python3
"""GLIM3_58: skewed 8-form/24-relation binary prototype basis.

Thirty-two learned 64-bit prototypes classify the current GLIM word in the
matched control. The candidate preserves eight form prototypes and assigns
twenty-four to current/previous XNOR transitions. Total parameters and operations
remain identical. This is a persistent basis, not a per-sequence cache.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_58_local_skewed_binary_prototype_basis_results.json"
CODE_VERSION = "GLIM3_58_LOCAL_SKEWED_BINARY_PROTOTYPE_BASIS_V1"
PROTOTYPES = 32


class BinaryPrototypeBasisCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.current = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.memory = g34.BinaryLinear(g34.STATE_BITS, g34.STATE_BITS)
        self.relation = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.prototype_weight = nn.Parameter(
            torch.empty(PROTOTYPES, g34.WORD_BITS)
        )
        nn.init.uniform_(self.prototype_weight, -0.25, 0.25)
        self.prototype_mix = g34.BinaryLinear(PROTOTYPES, g34.STATE_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, g34.STATE_BITS, device=device)

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        memory_word = state[:, : g34.WORD_BITS]
        transition = g34.binary_product(word, memory_word)
        prototype_weight = g34.binary_weight(self.prototype_weight)
        if self.config.second_round:
            split = PROTOTYPES // 4
            form_score = F.linear(word, prototype_weight[:split])
            relation_score = F.linear(transition, prototype_weight[split:])
            prototype_score = torch.cat((form_score, relation_score), dim=-1)
        else:
            prototype_score = F.linear(word, prototype_weight)
        prototype_score = prototype_score / math.sqrt(g34.WORD_BITS)
        activation = g34.hard_sign(prototype_score)
        next_state = g34.hard_sign(
            (
                self.current(word)
                + self.memory(state)
                + self.relation(transition)
                + self.prototype_mix(activation)
            )
            / math.sqrt(4.0)
        )
        return next_state, next_state, {
            "relation": transition,
            "error": activation,
            "prototype_positive": (activation > 0).float().mean(),
            "prototype_unique": torch.unique(activation.detach(), dim=0).size(0)
            / max(activation.size(0), 1),
        }

    def eligible_ops(self) -> int:
        return (
            2 * g34.WORD_BITS * g34.STATE_BITS
            + g34.STATE_BITS * g34.STATE_BITS
            + g34.WORD_BITS * PROTOTYPES
            + PROTOTYPES * g34.STATE_BITS
        )


def build_cell(config: g34.CellConfig) -> BinaryPrototypeBasisCell:
    if config.name == "direct_xnor" or config.family == "binary_prototype_basis":
        return BinaryPrototypeBasisCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "binary_prototype_basis",
            rotation=1,
            second_round=False,
        ),
        g34.CellConfig(
            "skewed_binary_prototype_basis",
            "binary_prototype_basis",
            rotation=1,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_58_LOCAL_SKEWED_BINARY_PROTOTYPE_BASIS"
    g34.EXPERIMENT_QUESTION = (
        "Does a matched 8-form plus 24-relation binary prototype split preserve "
        "the 32-relation meaning gain while reducing its form and BPC cost?"
    )
    g34.VERDICT_HEADER = "GLIM3 58 - SKEWED BINARY PROTOTYPE BASIS VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_prototypes(device: torch.device) -> None:
    torch.manual_seed(58099)
    control = BinaryPrototypeBasisCell(candidate_configs()[0]).to(device)
    candidate = BinaryPrototypeBasisCell(candidate_configs()[1]).to(device)
    control.load_state_dict(candidate.state_dict())
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("parameter mismatch")
    generator = torch.Generator(device=device).manual_seed(58100)
    state = candidate.initial(16, device)
    word = torch.randint(
        0, 2, (16, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    next_state, read, debug = candidate(word, state)
    if not torch.all(next_state.abs() == 1) or not torch.equal(next_state, read):
        raise AssertionError("prototype state escaped bipolar recurrence")
    if not 0.0 <= float(debug["prototype_positive"].item()) <= 1.0:
        raise AssertionError("invalid prototype density")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("operation mismatch")
    print(
        "[VERIFY-58] matched 32 prototypes/ops, 8+24 split, bipolar state, and "
        "shared frame compiler PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=58000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_prototypes(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["prototype_basis"] = {
            "count": PROTOTYPES,
            "prototype_bits": g34.WORD_BITS,
            "control_source": "current GLIM word",
            "candidate_source": "8 current-word plus 24 XNOR-transition prototypes",
            "extra_recurrent_state_bits_vs_control": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
