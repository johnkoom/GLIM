#!/usr/bin/env python3
"""GLIM3_85: GLIM-slot-preserving binary pair-state triangle.

GLIM3_35's explicit single-state plus pair-state recurrence reproduced semantic
and suffix-pair gains, but arbitrary whole-word rotations erased GLIM structure
and left repetition. Both arms here use the same recycled pair-triangle formula.
The control keeps the old global rotations; the candidate rotates only inside
each of the six reversible GLIM fields. Parameters, state, and XNOR work match.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_85_local_glim_slot_pair_triangle_results.json"
CODE_VERSION = "GLIM3_85_LOCAL_GLIM_SLOT_PAIR_TRIANGLE_V1"

SLOT_GROUPS = (
    tuple(range(0, 5)) + (58,),
    tuple(range(5, 21)) + (59,),
    tuple(range(21, 25)) + (60,),
    tuple(range(25, 35)) + (61,),
    tuple(range(35, 40)) + (62,),
    tuple(range(40, 58)) + (63,),
)


class GLIMSlotPairTriangleCell(nn.Module):
    """64-bit single state plus 64-bit directed relation state."""

    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        width = g34.WORD_BITS

        self.pair_memory = g34.BinaryLinear(width, width)
        self.pair_edge = g34.BinaryLinear(width, width)
        self.pair_triangle = g34.BinaryLinear(width, width)

        self.single_memory = g34.BinaryLinear(width, width)
        self.single_word = g34.BinaryLinear(width, width)
        self.single_pair = g34.BinaryLinear(width, width)
        self.single_context = g34.BinaryLinear(width, width)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, g34.STATE_BITS, device=device)

    @staticmethod
    def _slot_roll(value: torch.Tensor, shift: int) -> torch.Tensor:
        result = torch.zeros_like(value)
        for group in SLOT_GROUPS:
            index = torch.as_tensor(group, device=value.device, dtype=torch.long)
            rolled = torch.roll(value.index_select(-1, index), shift, dims=-1)
            result = result.index_add(-1, index, rolled)
        return result

    def _rotate(self, value: torch.Tensor, shift: int) -> torch.Tensor:
        if self.config.error_read:
            return self._slot_roll(value, shift)
        return torch.roll(value, shift, dims=-1)

    def forward(
        self,
        word: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        single, pair = state.chunk(2, dim=-1)
        edge = g34.binary_product(
            word,
            self._rotate(single, self.config.rotation),
        )
        triangle = g34.binary_product(
            edge,
            self._rotate(pair, 2 * self.config.rotation + 1),
        )

        next_pair = g34.hard_sign(
            (
                self.pair_memory(pair)
                + self.pair_edge(edge)
                + self.pair_triangle(triangle)
            )
            / math.sqrt(3.0)
        )
        pair_context = g34.binary_product(
            word,
            self._rotate(next_pair, self.config.rotation + 2),
        )
        next_single = g34.hard_sign(
            (
                self.single_memory(single)
                + self.single_word(word)
                + self.single_pair(next_pair)
                + self.single_context(pair_context)
            )
            / math.sqrt(4.0)
        )

        recycled_edge = g34.binary_product(
            next_pair,
            self._rotate(next_single, 3 * self.config.rotation + 1),
        )
        next_pair = g34.hard_sign(
            (
                self.pair_memory(next_pair)
                + self.pair_edge(edge)
                + self.pair_triangle(recycled_edge)
            )
            / math.sqrt(3.0)
        )

        next_state = torch.cat((next_single, next_pair), dim=-1)
        return next_state, next_state, {
            "relation": next_pair,
            "error": edge,
            "triangle": triangle,
        }

    def eligible_ops(self) -> int:
        width = g34.WORD_BITS
        total = 7 * width * width + 3 * width
        return total + 3 * width * width + width


def build_cell(config: g34.CellConfig) -> nn.Module:
    if config.name == "direct_xnor" or config.family == "glim_slot_pair_triangle":
        return GLIMSlotPairTriangleCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "glim_slot_pair_triangle",
            rotation=3,
            error_read=False,
            second_round=True,
        ),
        g34.CellConfig(
            "glim_slot_pair_triangle",
            "glim_slot_pair_triangle",
            rotation=3,
            error_read=True,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_85_LOCAL_GLIM_SLOT_PAIR_TRIANGLE"
    g34.EXPERIMENT_QUESTION = (
        "Does preserving GLIM field boundaries inside recycled binary pair-state "
        "triangle composition make its semantic gain structural and stable?"
    )
    g34.VERDICT_HEADER = "GLIM3 85 - GLIM SLOT PAIR TRIANGLE VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_glim_slot_pair(device: torch.device) -> None:
    flat = [index for group in SLOT_GROUPS for index in group]
    if sorted(flat) != list(range(g34.WORD_BITS)):
        raise AssertionError("GLIM slot groups do not partition the 64-bit word")

    torch.manual_seed(85099)
    control = GLIMSlotPairTriangleCell(candidate_configs()[0]).to(device)
    candidate = GLIMSlotPairTriangleCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible XNOR work")

    tagged = torch.arange(g34.WORD_BITS, device=device).float()[None]
    rolled = candidate._slot_roll(tagged, 7)
    restored = candidate._slot_roll(rolled, -7)
    if not torch.equal(restored, tagged):
        raise AssertionError("slot rotation is not exactly reversible")
    for group in SLOT_GROUPS:
        index = torch.as_tensor(group, device=device, dtype=torch.long)
        values = set(rolled.index_select(-1, index).flatten().tolist())
        if values != set(float(item) for item in group):
            raise AssertionError("slot rotation crossed a GLIM field boundary")
    if torch.equal(control._rotate(tagged, 7), candidate._rotate(tagged, 7)):
        raise AssertionError("global and GLIM-slot rotations are identical")

    generator = torch.Generator(device=device).manual_seed(85100)
    word = torch.randint(
        0, 2, (32, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    state = torch.randint(
        0, 2, (32, g34.STATE_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    next_state, read, _ = candidate(word, state)
    if not torch.all(next_state.abs() == 1) or not torch.equal(next_state, read):
        raise AssertionError("slot pair triangle escaped bipolar recurrence")
    loss = next_state.float().square().mean()
    loss.backward()
    gradients = [p.grad for p in candidate.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise AssertionError("slot pair triangle gradient is not finite")
    print(
        "[VERIFY-85] matched params/XNOR work, reversible field-local rotations, "
        "bipolar pair recurrence, and finite gradients PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=160)
    parser.add_argument("--extend-steps", type=int, default=160)
    parser.add_argument("--confirm-steps", type=int, default=240)
    parser.add_argument("--seed", type=int, default=85000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_glim_slot_pair(device)
    if args.self_test:
        return

    payload = g34.run(args, device)
    payload["glim_slot_pair_triangle"] = {
        "slot_groups": [list(group) for group in SLOT_GROUPS],
        "control_rotation": "global whole-word rotation",
        "candidate_rotation": "reversible within-field GLIM rotation",
        "additional_state_bits": 0,
        "actual_packed_xnor": 0,
    }
    g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
