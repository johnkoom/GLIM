#!/usr/bin/env python3
"""GLIM3_79: 32-direction sign/magnitude relation basis.

GLIM3_56 kept 32 relation directions and showed semantic gains but only one bit
per direction. GLIM3_76 kept four sign/magnitude bits but only 16 directions and
showed BPC/repetition stability without durable semantic gain. This experiment
keeps both: 32 learned binary relation directions with four bits each. A matched
control repeats each direction sign four times.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34
import GLIM3_75_LOCAL_MULTIBIT_RELATION_DISTANCE as g75
import GLIM3_76_LOCAL_SIGN_MAGNITUDE_RELATION as g76


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_79_local_wide_sign_magnitude_relation_results.json"
CODE_VERSION = "GLIM3_79_LOCAL_WIDE_SIGN_MAGNITUDE_RELATION_V1"
PROTOTYPES = 32
ACTIVATION_BITS = PROTOTYPES * g75.DISTANCE_PLANES


def configure_width() -> None:
    g75.PROTOTYPES = PROTOTYPES
    g75.ACTIVATION_BITS = ACTIVATION_BITS


def build_cell(config: g34.CellConfig) -> g76.SignMagnitudeRelationCell:
    if config.name == "direct_xnor" or config.family == "wide_sign_magnitude":
        return g76.SignMagnitudeRelationCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "wide_sign_magnitude",
            rotation=1,
            second_round=False,
        ),
        g34.CellConfig(
            "wide_sign_magnitude_relation",
            "wide_sign_magnitude",
            rotation=1,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    configure_width()
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_79_LOCAL_WIDE_SIGN_MAGNITUDE_RELATION"
    g34.EXPERIMENT_QUESTION = (
        "Do 32 learned binary relation directions with four sign/magnitude bits "
        "combine the semantic gain of GLIM3_56 with the stability of GLIM3_76?"
    )
    g34.VERDICT_HEADER = "GLIM3 79 - WIDE SIGN MAGNITUDE RELATION VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_wide_sign_magnitude(device: torch.device) -> None:
    torch.manual_seed(79099)
    control = build_cell(candidate_configs()[0]).to(device)
    candidate = build_cell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if control.prototype_weight.shape != (PROTOTYPES, g34.WORD_BITS):
        raise AssertionError("wide relation direction count changed")
    if control.prototype_mix.weight.shape[1] != ACTIVATION_BITS:
        raise AssertionError("wide relation activation width changed")
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible XNOR work")

    scores = torch.tensor(
        [-5.0, -2.0, -1.0, 1.0, 2.0, 5.0], device=device
    )[:, None].expand(-1, PROTOTYPES)
    control_bits = control._activation(scores).view(
        -1, PROTOTYPES, g75.DISTANCE_PLANES
    )
    candidate_bits = candidate._activation(scores).view(
        -1, PROTOTYPES, g75.DISTANCE_PLANES
    )
    if not torch.equal(
        control_bits, control_bits[:, :, :1].expand_as(control_bits)
    ):
        raise AssertionError("wide control did not repeat direction bits")
    if torch.equal(
        candidate_bits, candidate_bits[:, :, :1].expand_as(candidate_bits)
    ):
        raise AssertionError("wide candidate lost magnitude bits")

    generator = torch.Generator(device=device).manual_seed(79100)
    state = candidate.initial(32, device)
    word = torch.randint(
        0, 2, (32, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    next_state, read, _ = candidate(word, state)
    if not torch.all(next_state.abs() == 1) or not torch.equal(next_state, read):
        raise AssertionError("wide relation recurrence escaped bipolar state")
    print(
        "[VERIFY-79] matched 32x4 basis/params/XNOR work, repeated-sign control, "
        "sign/magnitude candidate, and bipolar recurrence PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=79000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_wide_sign_magnitude(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["wide_sign_magnitude_relation"] = {
            "relation_directions": PROTOTYPES,
            "bits_per_direction": g75.DISTANCE_PLANES,
            "activation_bits": ACTIVATION_BITS,
            "raw_magnitude_thresholds": g76.RAW_MAGNITUDE_THRESHOLDS,
            "additional_recurrent_state_bits": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
