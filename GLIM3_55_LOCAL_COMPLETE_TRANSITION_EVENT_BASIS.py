#!/usr/bin/env python3
"""GLIM3_55: complete four-event GLIM bit-transition basis.

XNOR collapses 0->1 and 1->0 into the same mismatch bit. This candidate keeps
all four events (0->0, 0->1, 1->0, 1->1) as separate bipolar planes. The
control spends exactly the same parameters on duplicated current/XNOR bases.
Inference remains binary-weight, binary-state,
XNOR/popcount/threshold compatible; training still uses float STE.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_55_local_complete_transition_event_basis_results.json"
CODE_VERSION = "GLIM3_55_LOCAL_COMPLETE_TRANSITION_EVENT_BASIS_V1"
BASE_MODEL = g34.TinyGLIMMeaningLM


def event_plane(mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask, torch.ones_like(mask, dtype=torch.float32), -torch.ones_like(mask, dtype=torch.float32))


class FourStateTransitionCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.memory = g34.BinaryLinear(g34.STATE_BITS, g34.STATE_BITS)
        self.feature_a = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.feature_b = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.feature_c = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.feature_d = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, g34.STATE_BITS, device=device)

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        memory_word = state[:, : g34.WORD_BITS]
        mismatch = g34.binary_product(word, memory_word)
        if self.config.second_round:
            stay_zero = event_plane((memory_word < 0) & (word < 0))
            rise = event_plane((memory_word < 0) & (word > 0))
            fall = event_plane((memory_word > 0) & (word < 0))
            stay_one = event_plane((memory_word > 0) & (word > 0))
            features = (stay_zero, rise, fall, stay_one)
        else:
            stay_zero = word
            rise = mismatch
            fall = torch.roll(word, 1, dims=-1)
            stay_one = torch.roll(mismatch, 1, dims=-1)
            features = (stay_zero, rise, fall, stay_one)
        next_state = g34.hard_sign(
            (
                self.memory(state)
                + self.feature_a(features[0])
                + self.feature_b(features[1])
                + self.feature_c(features[2])
                + self.feature_d(features[3])
            )
            / math.sqrt(5.0)
        )
        return next_state, next_state, {
            "relation": features[1],
            "error": features[2],
            "stay_zero_positive": (stay_zero > 0).float().mean(),
            "rise_positive": (rise > 0).float().mean(),
            "fall_positive": (fall > 0).float().mean(),
            "stay_one_positive": (stay_one > 0).float().mean(),
        }

    def eligible_ops(self) -> int:
        return (
            4 * g34.WORD_BITS * g34.STATE_BITS
            + g34.STATE_BITS * g34.STATE_BITS
        )


def build_cell(config: g34.CellConfig) -> FourStateTransitionCell:
    if config.name == "direct_xnor" or config.family == "four_state_transition":
        return FourStateTransitionCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "four_state_transition",
            rotation=1,
            second_round=False,
        ),
        g34.CellConfig(
            "complete_transition_event_basis",
            "four_state_transition",
            rotation=1,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_55_LOCAL_COMPLETE_TRANSITION_EVENT_BASIS"
    g34.EXPERIMENT_QUESTION = (
        "Does a complete four-event GLIM transition basis beat a matched four-plane "
        "duplicated current/XNOR basis?"
    )
    g34.VERDICT_HEADER = "GLIM3 55 - COMPLETE TRANSITION EVENT BASIS VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_transition_basis(device: torch.device) -> None:
    generator = torch.Generator(device=device).manual_seed(55099)
    left = torch.randint(
        0, 2, (64, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    right = -left
    forward_xnor = g34.binary_product(right, left)
    reverse_xnor = g34.binary_product(left, right)
    if not torch.equal(forward_xnor, reverse_xnor):
        raise AssertionError("XNOR swap collision was not reproduced")
    forward_rise = event_plane((left < 0) & (right > 0))
    reverse_rise = event_plane((right < 0) & (left > 0))
    if torch.equal(forward_rise, reverse_rise):
        raise AssertionError("directed event planes did not break the XNOR collision")

    control = FourStateTransitionCell(candidate_configs()[0]).to(device)
    candidate = FourStateTransitionCell(candidate_configs()[1]).to(device)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("parameter mismatch")
    state = candidate.initial(8, device)
    stepped, _, debug = candidate(left[:8], state)
    if not torch.all(stepped.abs() == 1):
        raise AssertionError("candidate state escaped bipolar values")
    event_mass = (
        debug["stay_zero_positive"]
        + debug["rise_positive"]
        + debug["fall_positive"]
        + debug["stay_one_positive"]
    )
    if abs(float(event_mass.item()) - 1.0) > 1e-6:
        raise AssertionError("four transition planes are not one-hot")
    print(
        "[VERIFY-55] XNOR collision reproduced; complete one-hot transition events, "
        "matched params, and bipolar state PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=55000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_transition_basis(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["transition_basis"] = {
            "control": "four matched planes from duplicated current and XNOR features",
            "candidate": "separate 0-to-0, 0-to-1, 1-to-0, and 1-to-1 planes",
            "extra_parameters_vs_control": 0,
            "extra_recurrent_state_bits_vs_control": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
