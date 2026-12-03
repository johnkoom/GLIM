#!/usr/bin/env python3
"""GLIM3_82: role-preserving binary interaction prototypes.

GLIM3_81 showed that exact current|previous role lanes can carry structure, but
its additive prototype score did not reproduce across seeds. This experiment
keeps both original 64-bit roles and adds a third directed interaction lane:
rotate(current, 1) XNOR previous. Thirty-two learned binary prototypes therefore
see the uncompressed roles and their explicit multiplicative relation. The
matched control uses current in both roles and performs identical work.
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
DEFAULT_RESULTS = ROOT / "glim3_82_local_role_bound_binary_interaction_results.json"
CODE_VERSION = "GLIM3_82_LOCAL_ROLE_BOUND_BINARY_INTERACTION_V1"
PAIR_BITS = 3 * g34.WORD_BITS
PROTOTYPES = 32


class RoleBoundBinaryInteractionCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.current = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.memory = g34.BinaryLinear(g34.STATE_BITS, g34.STATE_BITS)
        self.relation = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.prototype_weight = nn.Parameter(torch.empty(PROTOTYPES, PAIR_BITS))
        nn.init.uniform_(self.prototype_weight, -0.25, 0.25)
        self.prototype_mix = g34.BinaryLinear(PROTOTYPES, g34.STATE_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, g34.STATE_BITS, device=device)

    def _pair_source(
        self, word: torch.Tensor, memory_word: torch.Tensor
    ) -> torch.Tensor:
        second_role = memory_word if self.config.second_round else word
        directed_interaction = g34.binary_product(
            torch.roll(word, shifts=1, dims=-1), second_role
        )
        return torch.cat((word, second_role, directed_interaction), dim=-1)

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        memory_word = state[:, : g34.WORD_BITS]
        transition = g34.binary_product(word, memory_word)
        pair_source = self._pair_source(word, memory_word)
        prototype_score = F.linear(
            pair_source,
            g34.binary_weight(self.prototype_weight),
        ) / math.sqrt(PAIR_BITS)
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
            "pair_source": pair_source,
            "pair_role_disagreement": (
                pair_source[:, : g34.WORD_BITS]
                != pair_source[:, g34.WORD_BITS : 2 * g34.WORD_BITS]
            ).float().mean(),
            "interaction_positive": (
                pair_source[:, 2 * g34.WORD_BITS :] > 0
            ).float().mean(),
            "prototype_positive": (activation > 0).float().mean(),
            "prototype_unique": torch.unique(
                activation.detach(), dim=0
            ).size(0)
            / max(activation.size(0), 1),
        }

    def eligible_ops(self) -> int:
        return (
            2 * g34.WORD_BITS * g34.STATE_BITS
            + g34.STATE_BITS * g34.STATE_BITS
            + PAIR_BITS * PROTOTYPES
            + PROTOTYPES * g34.STATE_BITS
        )


def build_cell(config: g34.CellConfig) -> RoleBoundBinaryInteractionCell:
    if config.name == "direct_xnor" or config.family == "role_bound_interaction":
        return RoleBoundBinaryInteractionCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "role_bound_interaction",
            rotation=1,
            second_round=False,
        ),
        g34.CellConfig(
            "role_bound_binary_interaction",
            "role_bound_interaction",
            rotation=1,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_82_LOCAL_ROLE_BOUND_BINARY_INTERACTION"
    g34.EXPERIMENT_QUESTION = (
        "Does preserving current|previous roles plus their directed binary "
        "interaction create reproducible continuation meaning?"
    )
    g34.VERDICT_HEADER = "GLIM3 82 - ROLE BOUND BINARY INTERACTION VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_role_bound_interaction(device: torch.device) -> None:
    torch.manual_seed(82099)
    control = RoleBoundBinaryInteractionCell(candidate_configs()[0]).to(device)
    candidate = RoleBoundBinaryInteractionCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible XNOR work")

    generator = torch.Generator(device=device).manual_seed(82100)
    word = torch.randint(
        0, 2, (64, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    memory = torch.randint(
        0, 2, (64, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    control_source = control._pair_source(word, memory)
    candidate_source = candidate._pair_source(word, memory)
    if not torch.equal(control_source[:, : g34.WORD_BITS], word) or not torch.equal(
        control_source[:, g34.WORD_BITS : 2 * g34.WORD_BITS], word
    ):
        raise AssertionError("matched control is not current|current")
    if not torch.equal(candidate_source[:, : g34.WORD_BITS], word) or not torch.equal(
        candidate_source[:, g34.WORD_BITS : 2 * g34.WORD_BITS], memory
    ):
        raise AssertionError("candidate is not current|previous")
    swapped = candidate._pair_source(memory, word)
    if torch.equal(candidate_source, swapped):
        raise AssertionError("role-bound source erased order")
    if not torch.all(candidate_source.abs() == 1):
        raise AssertionError("role-bound source escaped bipolar bits")
    expected_control_interaction = g34.binary_product(
        torch.roll(word, shifts=1, dims=-1), word
    )
    expected_candidate_interaction = g34.binary_product(
        torch.roll(word, shifts=1, dims=-1), memory
    )
    if not torch.equal(
        control_source[:, 2 * g34.WORD_BITS :], expected_control_interaction
    ):
        raise AssertionError("control interaction lane is not rotate(current) XNOR current")
    if not torch.equal(
        candidate_source[:, 2 * g34.WORD_BITS :], expected_candidate_interaction
    ):
        raise AssertionError("candidate interaction lane lost directed role binding")

    state = torch.randint(
        0, 2, (32, g34.STATE_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    control_state, control_read, control_debug = control(word[:32], state)
    candidate_state, candidate_read, candidate_debug = candidate(word[:32], state)
    if not torch.all(control_state.abs() == 1) or not torch.all(
        candidate_state.abs() == 1
    ):
        raise AssertionError("role-bound recurrence escaped bipolar state")
    if not torch.equal(control_state, control_read) or not torch.equal(
        candidate_state, candidate_read
    ):
        raise AssertionError("role-bound read differs from state")
    if float(control_debug["pair_role_disagreement"]) != 0.0:
        raise AssertionError("current|current control lanes disagree")
    if float(candidate_debug["pair_role_disagreement"]) <= 0.0:
        raise AssertionError("current|previous candidate lanes never disagree")
    print(
        "[VERIFY-82] matched state/params/XNOR work, exact role lanes, directed "
        "interaction lane, learned binary prototypes, and bipolar state PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=82000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_role_bound_interaction(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["role_bound_binary_interaction"] = {
            "pair_bits": PAIR_BITS,
            "prototype_count": PROTOTYPES,
            "control_source": "current|current|rotate(current)_xnor_current",
            "candidate_source": "current|previous|rotate(current)_xnor_previous",
            "additional_recurrent_state_bits": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
