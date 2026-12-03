#!/usr/bin/env python3
"""GLIM3_84: GLIM-slot-aligned temporal role prototypes.

GLIM3_81 found GLIM-vs-permuted structure but its dense 128-bit role prototypes
were seed-sensitive. This experiment respects the six reversible GLIM fields.
Each field owns eight learned binary prototypes over current-slot|previous-slot.
The matched control uses current-slot|current-slot with identical parameters,
state, and XNOR work. No embedding or float semantic coordinate is introduced.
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
DEFAULT_RESULTS = ROOT / "glim3_84_local_glim_slot_role_prototypes_results.json"
CODE_VERSION = "GLIM3_84_LOCAL_GLIM_SLOT_ROLE_PROTOTYPES_V1"
PROTOTYPES_PER_SLOT = 8
SLOT_GROUPS = (
    tuple(range(0, 5)) + (58,),
    tuple(range(5, 21)) + (59,),
    tuple(range(21, 25)) + (60,),
    tuple(range(25, 35)) + (61,),
    tuple(range(35, 40)) + (62,),
    tuple(range(40, 58)) + (63,),
)
ACTIVATION_BITS = len(SLOT_GROUPS) * PROTOTYPES_PER_SLOT


class GLIMSlotRolePrototypeCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.current = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.memory = g34.BinaryLinear(g34.STATE_BITS, g34.STATE_BITS)
        self.relation = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.prototype_weights = nn.ParameterList(
            [
                nn.Parameter(torch.empty(PROTOTYPES_PER_SLOT, 2 * len(group)))
                for group in SLOT_GROUPS
            ]
        )
        for weight in self.prototype_weights:
            nn.init.uniform_(weight, -0.25, 0.25)
        self.prototype_mix = g34.BinaryLinear(ACTIVATION_BITS, g34.STATE_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, g34.STATE_BITS, device=device)

    @staticmethod
    def _slot(value: torch.Tensor, group: tuple[int, ...]) -> torch.Tensor:
        index = torch.as_tensor(group, device=value.device, dtype=torch.long)
        return value.index_select(-1, index)

    def _slot_pairs(
        self, word: torch.Tensor, memory_word: torch.Tensor
    ) -> list[torch.Tensor]:
        second_role = memory_word if self.config.second_round else word
        return [
            torch.cat(
                (self._slot(word, group), self._slot(second_role, group)),
                dim=-1,
            )
            for group in SLOT_GROUPS
        ]

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        memory_word = state[:, : g34.WORD_BITS]
        transition = g34.binary_product(word, memory_word)
        slot_pairs = self._slot_pairs(word, memory_word)
        slot_activations = [
            g34.hard_sign(
                F.linear(pair, g34.binary_weight(weight))
                / math.sqrt(pair.size(-1))
            )
            for pair, weight in zip(slot_pairs, self.prototype_weights)
        ]
        activation = torch.cat(slot_activations, dim=-1)
        pair_source = torch.cat(slot_pairs, dim=-1)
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
                torch.cat(
                    [pair[:, : pair.size(-1) // 2] for pair in slot_pairs], dim=-1
                )
                != torch.cat(
                    [pair[:, pair.size(-1) // 2 :] for pair in slot_pairs], dim=-1
                )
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
            + sum(2 * len(group) * PROTOTYPES_PER_SLOT for group in SLOT_GROUPS)
            + ACTIVATION_BITS * g34.STATE_BITS
        )


def build_cell(config: g34.CellConfig) -> GLIMSlotRolePrototypeCell:
    if config.name == "direct_xnor" or config.family == "glim_slot_role":
        return GLIMSlotRolePrototypeCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "glim_slot_role",
            rotation=1,
            second_round=False,
        ),
        g34.CellConfig(
            "glim_slot_role_prototypes",
            "glim_slot_role",
            rotation=1,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_84_LOCAL_GLIM_SLOT_ROLE_PROTOTYPES"
    g34.EXPERIMENT_QUESTION = (
        "Does aligning temporal role prototypes to the six GLIM fields create "
        "reproducible usage meaning over matched current-only slot prototypes?"
    )
    g34.VERDICT_HEADER = "GLIM3 84 - GLIM SLOT ROLE PROTOTYPE VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_glim_slot_roles(device: torch.device) -> None:
    flat_groups = [index for group in SLOT_GROUPS for index in group]
    if sorted(flat_groups) != list(range(g34.WORD_BITS)):
        raise AssertionError("GLIM slot groups do not partition the 64-bit word")

    torch.manual_seed(84099)
    control = GLIMSlotRolePrototypeCell(candidate_configs()[0]).to(device)
    candidate = GLIMSlotRolePrototypeCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible XNOR work")

    generator = torch.Generator(device=device).manual_seed(84100)
    word = torch.randint(
        0, 2, (64, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    memory = torch.randint(
        0, 2, (64, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    control_pairs = control._slot_pairs(word, memory)
    candidate_pairs = candidate._slot_pairs(word, memory)
    swapped_pairs = candidate._slot_pairs(memory, word)
    for group, control_pair, candidate_pair in zip(
        SLOT_GROUPS, control_pairs, candidate_pairs
    ):
        current_slot = candidate._slot(word, group)
        memory_slot = candidate._slot(memory, group)
        width = len(group)
        if not torch.equal(control_pair[:, :width], current_slot) or not torch.equal(
            control_pair[:, width:], current_slot
        ):
            raise AssertionError("matched slot control is not current|current")
        if not torch.equal(candidate_pair[:, :width], current_slot) or not torch.equal(
            candidate_pair[:, width:], memory_slot
        ):
            raise AssertionError("candidate slot is not current|previous")
    candidate_source = torch.cat(candidate_pairs, dim=-1)
    swapped_source = torch.cat(swapped_pairs, dim=-1)
    if torch.equal(candidate_source, swapped_source):
        raise AssertionError("slot role prototypes erased temporal order")
    if not torch.all(candidate_source.abs() == 1):
        raise AssertionError("slot role source escaped bipolar bits")

    state = torch.randint(
        0, 2, (32, g34.STATE_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    control_state, control_read, control_debug = control(word[:32], state)
    candidate_state, candidate_read, candidate_debug = candidate(word[:32], state)
    if not torch.all(control_state.abs() == 1) or not torch.all(
        candidate_state.abs() == 1
    ):
        raise AssertionError("slot role recurrence escaped bipolar state")
    if not torch.equal(control_state, control_read) or not torch.equal(
        candidate_state, candidate_read
    ):
        raise AssertionError("slot role read differs from state")
    if float(control_debug["pair_role_disagreement"]) != 0.0:
        raise AssertionError("current|current control lanes disagree")
    if float(candidate_debug["pair_role_disagreement"]) <= 0.0:
        raise AssertionError("current|previous candidate lanes never disagree")
    print(
        "[VERIFY-84] exact six-slot partition, matched params/XNOR work, ordered "
        "slot roles, learned binary prototypes, and bipolar state PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=84000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_glim_slot_roles(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["glim_slot_role_prototypes"] = {
            "slot_groups": [list(group) for group in SLOT_GROUPS],
            "prototypes_per_slot": PROTOTYPES_PER_SLOT,
            "activation_bits": ACTIVATION_BITS,
            "control_source": "current_slot|current_slot",
            "candidate_source": "current_slot|previous_semantic_slot",
            "additional_recurrent_state_bits": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
