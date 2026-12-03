#!/usr/bin/env python3
"""GLIM3_83: multi-bit XNOR distance over exact temporal role pairs.

GLIM3_81 preserved current and previous semantic roles but collapsed each
128-bit prototype correlation to one sign, producing seed-sensitive gains. Both
arms here classify the same exact current|previous pair. The control repeats one
sign across four planes; the candidate preserves correlation magnitude with four
fixed integer thresholds. Parameters, recurrent state, and XNOR work are matched.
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
DEFAULT_RESULTS = ROOT / "glim3_83_local_multibit_role_pair_distance_results.json"
CODE_VERSION = "GLIM3_83_LOCAL_MULTIBIT_ROLE_PAIR_DISTANCE_V1"

PROTOTYPES = 16
DISTANCE_PLANES = 4
ACTIVATION_BITS = PROTOTYPES * DISTANCE_PLANES
PAIR_BITS = 2 * g34.WORD_BITS
RAW_THRESHOLDS = (-32, -12, 12, 32)
NORMALIZED_THRESHOLDS = tuple(
    value / math.sqrt(PAIR_BITS) for value in RAW_THRESHOLDS
)


class MultiBitRolePairDistanceCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.current = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.memory = g34.BinaryLinear(g34.STATE_BITS, g34.STATE_BITS)
        self.relation = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.prototype_weight = nn.Parameter(
            torch.empty(PROTOTYPES, PAIR_BITS)
        )
        nn.init.uniform_(self.prototype_weight, -0.25, 0.25)
        self.prototype_mix = g34.BinaryLinear(
            ACTIVATION_BITS, g34.STATE_BITS
        )

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, g34.STATE_BITS, device=device)

    @staticmethod
    def _pair_source(
        word: torch.Tensor, memory_word: torch.Tensor
    ) -> torch.Tensor:
        return torch.cat((word, memory_word), dim=-1)

    def _activation(self, score: torch.Tensor) -> torch.Tensor:
        if self.config.second_round:
            planes = [
                g34.hard_sign(score - threshold)
                for threshold in NORMALIZED_THRESHOLDS
            ]
            encoded = torch.stack(planes, dim=-1)
        else:
            sign = g34.hard_sign(score)
            encoded = sign[:, :, None].expand(
                -1, -1, DISTANCE_PLANES
            )
        return encoded.reshape(score.size(0), ACTIVATION_BITS)

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        memory_word = state[:, : g34.WORD_BITS]
        transition = g34.binary_product(word, memory_word)
        pair_source = self._pair_source(word, memory_word)
        prototype_score = F.linear(
            pair_source,
            g34.binary_weight(self.prototype_weight),
        ) / math.sqrt(PAIR_BITS)
        activation = self._activation(prototype_score)
        next_state = g34.hard_sign(
            (
                self.current(word)
                + self.memory(state)
                + self.relation(transition)
                + self.prototype_mix(activation)
            )
            / math.sqrt(4.0)
        )
        patterns = activation.view(
            activation.size(0), PROTOTYPES, DISTANCE_PLANES
        )
        return next_state, next_state, {
            "relation": transition,
            "error": activation,
            "pair_source": pair_source,
            "pair_role_disagreement": (
                pair_source[:, : g34.WORD_BITS]
                != pair_source[:, g34.WORD_BITS :]
            ).float().mean(),
            "distance_planes": patterns,
            "distance_positive": (activation > 0).float().mean(),
            "distance_pattern_unique": torch.unique(
                patterns.detach().reshape(-1, DISTANCE_PLANES), dim=0
            ).size(0),
        }

    def eligible_ops(self) -> int:
        return (
            2 * g34.WORD_BITS * g34.STATE_BITS
            + g34.STATE_BITS * g34.STATE_BITS
            + PAIR_BITS * PROTOTYPES
            + ACTIVATION_BITS * g34.STATE_BITS
        )


def build_cell(config: g34.CellConfig) -> MultiBitRolePairDistanceCell:
    if config.name == "direct_xnor" or config.family == "multibit_role_pair":
        return MultiBitRolePairDistanceCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "multibit_role_pair",
            rotation=1,
            second_round=False,
        ),
        g34.CellConfig(
            "multibit_role_pair_distance",
            "multibit_role_pair",
            rotation=1,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_83_LOCAL_MULTIBIT_ROLE_PAIR_DISTANCE"
    g34.EXPERIMENT_QUESTION = (
        "Does preserving exact role-pair XNOR strength as four threshold bits "
        "make temporal meaning reproducible over a repeated-sign control?"
    )
    g34.VERDICT_HEADER = "GLIM3 83 - MULTIBIT ROLE PAIR DISTANCE VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_multibit_role_pair(device: torch.device) -> None:
    torch.manual_seed(83099)
    control = MultiBitRolePairDistanceCell(candidate_configs()[0]).to(device)
    candidate = MultiBitRolePairDistanceCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible XNOR work")

    scores = torch.tensor(
        [-4.0, -2.0, 0.0, 2.0, 4.0], device=device
    )[:, None].expand(-1, PROTOTYPES)
    control_bits = control._activation(scores).view(
        -1, PROTOTYPES, DISTANCE_PLANES
    )
    candidate_bits = candidate._activation(scores).view(
        -1, PROTOTYPES, DISTANCE_PLANES
    )
    if not torch.equal(
        control_bits, control_bits[:, :, :1].expand_as(control_bits)
    ):
        raise AssertionError("control did not repeat one sign bit")
    if torch.equal(
        candidate_bits, candidate_bits[:, :, :1].expand_as(candidate_bits)
    ):
        raise AssertionError("candidate did not preserve distance levels")
    if not torch.all(candidate_bits[:, :, :-1] >= candidate_bits[:, :, 1:]):
        raise AssertionError("distance threshold code is not monotone")

    generator = torch.Generator(device=device).manual_seed(83100)
    state = candidate.initial(32, device)
    word = torch.randint(
        0, 2, (32, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    memory_word = torch.randint(
        0, 2, (32, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    pair_source = candidate._pair_source(word, memory_word)
    if not torch.equal(pair_source[:, : g34.WORD_BITS], word) or not torch.equal(
        pair_source[:, g34.WORD_BITS :], memory_word
    ):
        raise AssertionError("exact current|previous role pair was not preserved")
    if torch.equal(pair_source, candidate._pair_source(memory_word, word)):
        raise AssertionError("role pair erased temporal order")
    next_state, read, debug = candidate(word, state)
    if not torch.all(next_state.abs() == 1) or not torch.equal(next_state, read):
        raise AssertionError("multi-bit relation state escaped bipolar recurrence")
    if int(debug["distance_pattern_unique"]) < 3:
        raise AssertionError("distance code collapsed synthetic score patterns")
    print(
        "[VERIFY-83] matched state/params/XNOR work, exact temporal role pair, "
        "and monotone four-plane integer distance code PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=83000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_multibit_role_pair(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["multibit_role_pair_distance"] = {
            "pair_bits": PAIR_BITS,
            "prototypes": PROTOTYPES,
            "distance_planes": DISTANCE_PLANES,
            "raw_popcount_thresholds": RAW_THRESHOLDS,
            "control": "one sign bit repeated four times",
            "candidate": "four monotone integer threshold bits",
            "additional_state_bits": 0,
            "additional_xnor": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
