#!/usr/bin/env python3
"""GLIM3_63: reversible current-conditioned binary relation binding.

GLIM3_62 showed that the 32-prototype bottleneck was causally active but
harmful. This candidate keeps every relation bit. A learned binary condition
derived from the current GLIM word recodes the relation by XNOR; applying the
same condition again recovers the original relation exactly.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_63_local_reversible_conditional_relation_results.json"
CODE_VERSION = "GLIM3_63_LOCAL_REVERSIBLE_CONDITIONAL_RELATION_V1"


class ReversibleConditionalRelationCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.current = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.memory = g34.BinaryLinear(g34.STATE_BITS, g34.STATE_BITS)
        self.direct_relation = g34.BinaryLinear(
            g34.WORD_BITS, g34.STATE_BITS
        )
        self.conditional = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.condition = g34.BinaryLinear(g34.WORD_BITS, g34.WORD_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, g34.STATE_BITS, device=device)

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        memory_word = state[:, : g34.WORD_BITS]
        relation = g34.binary_product(word, memory_word)
        condition = g34.hard_sign(self.condition(word))
        source = relation if self.config.second_round else word
        conditioned = g34.binary_product(source, condition)
        next_state = g34.hard_sign(
            (
                self.current(word)
                + self.memory(state)
                + self.direct_relation(relation)
                + self.conditional(conditioned)
            )
            / math.sqrt(4.0)
        )
        return next_state, next_state, {
            "relation": relation,
            "error": conditioned,
            "condition_positive": (condition > 0).float().mean(),
            "conditioned_unique": torch.unique(
                conditioned.detach(), dim=0
            ).size(0)
            / max(conditioned.size(0), 1),
        }

    def eligible_ops(self) -> int:
        return (
            3 * g34.WORD_BITS * g34.STATE_BITS
            + g34.STATE_BITS * g34.STATE_BITS
            + g34.WORD_BITS * g34.WORD_BITS
        )


def build_cell(config: g34.CellConfig) -> ReversibleConditionalRelationCell:
    # The shared foundry reconstructs its confirmation control with the
    # canonical direct_xnor family name rather than the screened family name.
    if (
        config.name == "direct_xnor"
        or config.family == "reversible_conditional_relation"
    ):
        return ReversibleConditionalRelationCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "reversible_conditional_relation",
            rotation=1,
            second_round=False,
        ),
        g34.CellConfig(
            "reversible_conditional_relation",
            "reversible_conditional_relation",
            rotation=1,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_63_LOCAL_REVERSIBLE_CONDITIONAL_RELATION"
    g34.EXPERIMENT_QUESTION = (
        "Does reversible current-conditioned XNOR binding of the complete GLIM "
        "relation improve continuation meaning without a prototype bottleneck?"
    )
    g34.VERDICT_HEADER = (
        "GLIM3 63 - REVERSIBLE CONDITIONAL RELATION VERDICT"
    )
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_reversible_binding(device: torch.device) -> None:
    torch.manual_seed(63099)
    configs = candidate_configs()
    control = ReversibleConditionalRelationCell(configs[0]).to(device)
    candidate = ReversibleConditionalRelationCell(configs[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible operations")

    generator = torch.Generator(device=device).manual_seed(63100)
    word = torch.randint(
        0, 2, (32, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    memory = torch.randint(
        0, 2, (32, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    relation = g34.binary_product(word, memory)
    condition = g34.hard_sign(candidate.condition(word))
    bound = g34.binary_product(relation, condition)
    recovered = g34.binary_product(bound, condition)
    if not torch.equal(recovered, relation):
        raise AssertionError("conditional XNOR binding is not reversible")

    state = candidate.initial(32, device)
    next_state, read, debug = candidate(word, state)
    if not torch.all(next_state.abs() == 1) or not torch.equal(
        next_state, read
    ):
        raise AssertionError("conditional relation escaped bipolar state")
    if float(debug["conditioned_unique"]) < 0.50:
        raise AssertionError("conditional relation collapsed synthetic identities")
    print(
        "[VERIFY-63] matched params/ops, exact XNOR recovery, bipolar state, "
        "and identity preservation PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=63000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_reversible_binding(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["conditional_relation"] = {
            "formula": "C = XNOR(XNOR(current, memory), sign(W current))",
            "inverse": "relation = XNOR(C, sign(W current))",
            "prototype_bottleneck_bits": 0,
            "discarded_relation_bits": 0,
            "extra_recurrent_state_bits_vs_control": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
