#!/usr/bin/env python3
"""GLIM3_80: non-commutative binary relation prototypes.

The relation prototypes in GLIM3_56 used XNOR(current, previous), which maps
A->B and B->A to the same code. This experiment keeps the same 32 prototypes
and recurrent formula. The matched control classifies the symmetric relation in
both halves. The candidate classifies 16 forward-rotated and 16 reverse-rotated
relations, introducing order without extra recurrent state or parameters.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34
import GLIM3_56_LOCAL_BINARY_RELATION_PROTOTYPE_BASIS as g56


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_80_local_directed_relation_prototypes_results.json"
CODE_VERSION = "GLIM3_80_LOCAL_DIRECTED_RELATION_PROTOTYPES_V1"
ROTATION = 7
HALF = g56.PROTOTYPES // 2


class DirectedRelationPrototypeCell(g56.BinaryPrototypeBasisCell):
    def _relation_sources(
        self, word: torch.Tensor, memory_word: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.config.second_round:
            forward = g34.binary_product(
                word, torch.roll(memory_word, ROTATION, dims=-1)
            )
            reverse = g34.binary_product(
                word, torch.roll(memory_word, -ROTATION, dims=-1)
            )
        else:
            # Two explicit matched relation lanes keep the registered bit-op
            # budget identical; both lanes deliberately erase pair order.
            forward = g34.binary_product(word, memory_word)
            reverse = g34.binary_product(word, memory_word)
        return forward, reverse

    def _prototype_activation(
        self, word: torch.Tensor, memory_word: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        forward, reverse = self._relation_sources(word, memory_word)
        weights = g34.binary_weight(self.prototype_weight)
        forward_score = F.linear(forward, weights[:HALF])
        reverse_score = F.linear(reverse, weights[HALF:])
        score = torch.cat((forward_score, reverse_score), dim=-1)
        activation = g34.hard_sign(score / math.sqrt(g34.WORD_BITS))
        return activation, forward, reverse

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        memory_word = state[:, : g34.WORD_BITS]
        transition = g34.binary_product(word, memory_word)
        activation, forward, reverse = self._prototype_activation(
            word, memory_word
        )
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
            "forward_relation": forward,
            "reverse_relation": reverse,
            "direction_disagreement": (forward != reverse).float().mean(),
            "prototype_positive": (activation > 0).float().mean(),
            "prototype_unique": torch.unique(
                activation.detach(), dim=0
            ).size(0)
            / max(activation.size(0), 1),
        }

    def eligible_ops(self) -> int:
        # Same 32x64 prototype projection as GLIM3_56. Both arms compute two
        # 64-bit relation lanes; candidate rotations are wiring permutations.
        return super().eligible_ops() + 2 * g34.WORD_BITS


def build_cell(config: g34.CellConfig) -> DirectedRelationPrototypeCell:
    if config.name == "direct_xnor" or config.family == "directed_prototypes":
        return DirectedRelationPrototypeCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "directed_prototypes",
            rotation=ROTATION,
            second_round=False,
        ),
        g34.CellConfig(
            "directed_relation_prototypes",
            "directed_prototypes",
            rotation=ROTATION,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_80_LOCAL_DIRECTED_RELATION_PROTOTYPES"
    g34.EXPERIMENT_QUESTION = (
        "Do matched forward/reverse rotated binary relation prototypes recover "
        "ordered continuation meaning lost by symmetric XNOR prototypes?"
    )
    g34.VERDICT_HEADER = "GLIM3 80 - DIRECTED RELATION PROTOTYPES VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_directed_relations(device: torch.device) -> None:
    torch.manual_seed(80099)
    control = DirectedRelationPrototypeCell(candidate_configs()[0]).to(device)
    candidate = DirectedRelationPrototypeCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible XNOR work")

    generator = torch.Generator(device=device).manual_seed(80100)
    left = torch.randint(
        0, 2, (64, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    right = torch.randint(
        0, 2, (64, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    control_ab = control._relation_sources(left, right)
    control_ba = control._relation_sources(right, left)
    if not torch.equal(control_ab[0], control_ba[0]) or not torch.equal(
        control_ab[1], control_ba[1]
    ):
        raise AssertionError("symmetric control unexpectedly preserved order")
    candidate_ab = candidate._relation_sources(left, right)
    candidate_ba = candidate._relation_sources(right, left)
    if torch.equal(candidate_ab[0], candidate_ba[0]) and torch.equal(
        candidate_ab[1], candidate_ba[1]
    ):
        raise AssertionError("directed candidate erased pair order")
    if not all(
        torch.all(value.abs() == 1)
        for value in (*candidate_ab, *candidate_ba)
    ):
        raise AssertionError("directed relation escaped bipolar bits")

    state = torch.randint(
        0, 2, (32, g34.STATE_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    word = left[:32]
    control_state, control_read, control_debug = control(word, state)
    candidate_state, candidate_read, candidate_debug = candidate(word, state)
    if not torch.all(control_state.abs() == 1) or not torch.all(
        candidate_state.abs() == 1
    ):
        raise AssertionError("directed prototype recurrence escaped bipolar state")
    if not torch.equal(control_state, control_read) or not torch.equal(
        candidate_state, candidate_read
    ):
        raise AssertionError("directed prototype read differs from state")
    if float(control_debug["direction_disagreement"]) != 0.0:
        raise AssertionError("symmetric control relation lanes disagree")
    if float(candidate_debug["direction_disagreement"]) <= 0.0:
        raise AssertionError("directed candidate relation lanes never disagree")
    print(
        "[VERIFY-80] matched state/params/XNOR work, symmetric control collision, "
        "non-commutative forward/reverse codes, and bipolar recurrence PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=80000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_directed_relations(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["directed_relation_prototypes"] = {
            "prototype_count": g56.PROTOTYPES,
            "forward_prototypes": HALF,
            "reverse_prototypes": HALF,
            "rotation": ROTATION,
            "control_relation": "symmetric XNOR in both lanes",
            "candidate_relation": "forward and reverse rotated XNOR",
            "additional_recurrent_state_bits": 0,
            "additional_parameters": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
