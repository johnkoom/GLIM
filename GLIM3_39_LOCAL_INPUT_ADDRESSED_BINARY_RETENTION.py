#!/usr/bin/env python3
"""GLIM3_39: GLIM-input-addressed selective binary state retention.

The 33-38 learned cells replace every semantic state bit at every character.
This experiment changes only that transition boundary. Both arms compute the
same binary input, memory, relation, direction, and address projections with
the same parameters and XNOR-eligible cost. The control overwrites the complete
state; the candidate writes only state bits selected by the current GLIM word
and preserves the rest exactly.

There is no decay, token embedding, float semantic target, attention cache, or
extra candidate parameter. The proposal and address are binary; the extra
candidate operation is a bitwise select.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_39_local_input_addressed_retention_results.json"
CODE_VERSION = "GLIM3_39_LOCAL_INPUT_ADDRESSED_BINARY_RETENTION_V1"


class InputAddressedRetentionCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.current = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.memory = g34.BinaryLinear(g34.STATE_BITS, g34.STATE_BITS)
        self.delta = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.direction = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.address = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, g34.STATE_BITS, device=device)

    def forward(
        self,
        word: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        memory_word = state[:, : g34.WORD_BITS]
        delta = g34.binary_product(word, memory_word)
        direction = torch.where(delta < 0, word, memory_word)
        address = g34.hard_sign(self.address(word))
        proposal = g34.hard_sign(
            (
                self.current(word)
                + self.memory(state)
                + self.delta(delta)
                + self.direction(direction)
                + address
            )
            / math.sqrt(5.0)
        )

        if self.config.second_round:
            write = (address + 1.0) * 0.5
            next_state = g34.hard_sign(write * proposal + (1.0 - write) * state)
        else:
            write = torch.ones_like(address)
            next_state = proposal
        return next_state, next_state, {
            "relation": direction,
            "error": delta,
            "write": write,
            "retained": 1.0 - write,
        }

    def eligible_ops(self) -> int:
        return 4 * g34.WORD_BITS * g34.STATE_BITS + g34.STATE_BITS * g34.STATE_BITS


def build_cell(config: g34.CellConfig) -> nn.Module:
    if config.name == "direct_xnor" or config.family == "input_addressed":
        return InputAddressedRetentionCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "input_addressed",
            rotation=1,
            second_round=False,
        ),
        g34.CellConfig(
            "input_addressed_retain",
            "input_addressed",
            rotation=1,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = 128
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_39_LOCAL_INPUT_ADDRESSED_BINARY_RETENTION"
    g34.EXPERIMENT_QUESTION = (
        "Does a learned binary address derived only from the current GLIM word "
        "preserve usage meaning better than full-state overwrite at equal XNOR cost?"
    )
    g34.VERDICT_HEADER = "GLIM3 39 - INPUT-ADDRESSED BINARY RETENTION VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_transition(device: torch.device) -> None:
    torch.manual_seed(39099)
    control_config, candidate_config = candidate_configs()
    control = InputAddressedRetentionCell(control_config).to(device)
    candidate = InputAddressedRetentionCell(candidate_config).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    word = torch.randint(0, 2, (8, g34.WORD_BITS), device=device).mul(2).sub(1).float()
    state = torch.randint(0, 2, (8, g34.STATE_BITS), device=device).mul(2).sub(1).float()
    control_next, _, control_debug = control(word, state)
    candidate_next, _, candidate_debug = candidate(word, state)
    address = candidate_debug["write"]
    if not torch.equal(candidate_next[address == 0], state[address == 0]):
        raise AssertionError("unaddressed state bits were not retained exactly")
    if not torch.equal(candidate_next[address == 1], control_next[address == 1]):
        raise AssertionError("addressed bits differ from the matched proposal")
    density = float(address.mean().item())
    if not 0.25 <= density <= 0.75:
        raise AssertionError(f"degenerate initial write density: {density:.3f}")

    candidate.zero_grad(set_to_none=True)
    candidate_next.mean().backward()
    gradients = [
        parameter.grad
        for parameter in candidate.parameters()
        if parameter.grad is not None
    ]
    if not gradients or not all(torch.isfinite(gradient).all() for gradient in gradients):
        raise AssertionError("input-addressed transition lost finite credit")
    print(f"[VERIFY-39] exact-retain=PASS write-density={density:.3f} gradients=PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=39000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    g34.verify_model(device)
    verify_transition(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["transition"] = {
            "control": "same binary proposal followed by full-state overwrite",
            "candidate": "current GLIM word addresses write bits; other bits retain exactly",
            "address_dependency": "current reversible 64-bit GLIM word only",
            "decay": False,
            "candidate_extra_parameters": 0,
            "candidate_extra_xnor": 0,
            "candidate_extra_bit_selects_per_token": g34.STATE_BITS,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
