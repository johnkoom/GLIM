#!/usr/bin/env python3
"""GLIM3_76: sign/magnitude XNOR relation code.

GLIM3_75 mixed relation direction and confidence in four correlated signed
threshold planes. This final distance-code test separates one direction bit
from three absolute-popcount confidence bits. The matched control repeats the
direction bit four times. Parameters, state, projections, and XNOR work match.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34
import GLIM3_75_LOCAL_MULTIBIT_RELATION_DISTANCE as g75


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_76_local_sign_magnitude_relation_results.json"
CODE_VERSION = "GLIM3_76_LOCAL_SIGN_MAGNITUDE_RELATION_V1"
RAW_MAGNITUDE_THRESHOLDS = (8, 16, 32)
MAGNITUDE_THRESHOLDS = tuple(
    value / math.sqrt(g34.WORD_BITS) for value in RAW_MAGNITUDE_THRESHOLDS
)


class SignMagnitudeRelationCell(g75.MultiBitRelationDistanceCell):
    def _activation(self, score: torch.Tensor) -> torch.Tensor:
        direction = g34.hard_sign(score)
        if self.config.second_round:
            magnitude = score.abs()
            planes = [direction] + [
                g34.hard_sign(magnitude - threshold)
                for threshold in MAGNITUDE_THRESHOLDS
            ]
            encoded = torch.stack(planes, dim=-1)
        else:
            encoded = direction[:, :, None].expand(
                -1, -1, g75.DISTANCE_PLANES
            )
        return encoded.reshape(score.size(0), g75.ACTIVATION_BITS)


def build_cell(config: g34.CellConfig) -> SignMagnitudeRelationCell:
    if config.name == "direct_xnor" or config.family == "sign_magnitude_relation":
        return SignMagnitudeRelationCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "sign_magnitude_relation",
            rotation=1,
            second_round=False,
        ),
        g34.CellConfig(
            "sign_magnitude_relation",
            "sign_magnitude_relation",
            rotation=1,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_76_LOCAL_SIGN_MAGNITUDE_RELATION"
    g34.EXPERIMENT_QUESTION = (
        "Does separating XNOR relation direction from three absolute confidence "
        "bits improve meaning over a matched repeated-sign bottleneck?"
    )
    g34.VERDICT_HEADER = "GLIM3 76 - SIGN MAGNITUDE RELATION VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_sign_magnitude(device: torch.device) -> None:
    torch.manual_seed(76099)
    control = SignMagnitudeRelationCell(candidate_configs()[0]).to(device)
    candidate = SignMagnitudeRelationCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible XNOR work")

    scores = torch.tensor(
        [-5.0, -3.0, -1.5, 0.5, 1.5, 3.0, 5.0], device=device
    )[:, None].expand(-1, g75.PROTOTYPES)
    control_bits = control._activation(scores).view(
        -1, g75.PROTOTYPES, g75.DISTANCE_PLANES
    )
    candidate_bits = candidate._activation(scores).view(
        -1, g75.PROTOTYPES, g75.DISTANCE_PLANES
    )
    if not torch.equal(
        control_bits, control_bits[:, :, :1].expand_as(control_bits)
    ):
        raise AssertionError("control did not repeat one direction bit")
    if not torch.equal(candidate_bits[:, :, 0], g34.hard_sign(scores)):
        raise AssertionError("candidate lost the relation direction bit")
    if not torch.all(
        candidate_bits[:, :, 1:-1] >= candidate_bits[:, :, 2:]
    ):
        raise AssertionError("magnitude confidence bits are not monotone")
    positive = candidate._activation(scores.abs()).view(
        -1, g75.PROTOTYPES, g75.DISTANCE_PLANES
    )
    negative = candidate._activation(-scores.abs()).view(
        -1, g75.PROTOTYPES, g75.DISTANCE_PLANES
    )
    if not torch.equal(positive[:, :, 1:], negative[:, :, 1:]):
        raise AssertionError("magnitude bits depend on relation direction")

    generator = torch.Generator(device=device).manual_seed(76100)
    state = candidate.initial(32, device)
    word = torch.randint(
        0, 2, (32, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    next_state, read, _ = candidate(word, state)
    if not torch.all(next_state.abs() == 1) or not torch.equal(next_state, read):
        raise AssertionError("sign/magnitude recurrence escaped bipolar state")
    print(
        "[VERIFY-76] matched state/params/XNOR work, repeated-sign control, "
        "and direction-independent magnitude confidence PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=76000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_sign_magnitude(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["sign_magnitude_relation"] = {
            "prototypes": g75.PROTOTYPES,
            "planes": g75.DISTANCE_PLANES,
            "direction_bits": 1,
            "raw_magnitude_thresholds": RAW_MAGNITUDE_THRESHOLDS,
            "additional_state_bits": 0,
            "additional_xnor": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
