#!/usr/bin/env python3
"""GLIM3_37: multi-horizon predictive meaning written in GLIM bits.

The hypothesis is deliberately narrow: usage meaning is the information that
helps a binary context state distinguish its true future GLIM frames from false
future frames. The control receives the same auxiliary head, parameter count,
and training-operation schedule but predicts only the immediate next frame.
The candidate predicts 1/4/16-step futures with direct bipolar XNOR agreement.

No token embedding or float semantic target is introduced. The target is the
same reversible 58-bit GLIM frame plus six deterministic field-parity bits.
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
DEFAULT_RESULTS = ROOT / "glim3_37_local_multi_horizon_predictive_results.json"
CODE_VERSION = "GLIM3_37_LOCAL_MULTI_HORIZON_PREDICTIVE_V1"

PREDICTIVE_WEIGHT = 0.35
CONTRAST_SCALE = 4.0
SCHEDULE_SPANS = (1, 4, 16)

BASE_MODEL = g34.TinyGLIMMeaningLM


class PredictiveMeaningLM(BASE_MODEL):
    def __init__(self, frame_table: torch.Tensor, config: g34.CellConfig) -> None:
        super().__init__(frame_table, config)
        self.future_frame = g34.BinaryLinear(g34.STATE_BITS, g34.WORD_BITS)

    def eligible_xnor_ops(self) -> int:
        return super().eligible_xnor_ops() + g34.STATE_BITS * g34.WORD_BITS


def build_cell(config: g34.CellConfig) -> nn.Module:
    if config.name == "direct_xnor" or config.family == "predictive_directional":
        return g34.DirectionalDualCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "predictive_directional",
            rotation=1,
            second_round=False,
        ),
        g34.CellConfig(
            "multi_horizon_predictive",
            "predictive_directional",
            rotation=1,
            second_round=True,
        ),
    ]


def predictive_relation_loss(
    model: PredictiveMeaningLM,
    states: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    losses = []
    multi_horizon = model.config.second_round
    sequence = states.size(1)
    for span in SCHEDULE_SPANS:
        usable = sequence - span + 1
        context = states[:, :usable]
        target_offset = span - 1 if multi_horizon else 0
        target_ids = y[:, target_offset : target_offset + usable]
        target = model.encode_frame(model.frame_table[target_ids])

        raw_prediction = model.future_frame(context)
        prediction = g34.hard_sign(raw_prediction)
        foil = target.roll(shifts=1, dims=0)
        positive = g34.binary_product(prediction, target).mean(dim=-1)
        negative = g34.binary_product(prediction, foil).mean(dim=-1)
        contrastive = F.softplus(-CONTRAST_SCALE * (positive - negative)).mean()
        bit_fit = F.softplus(-target * raw_prediction).mean()
        losses.append(contrastive + 0.25 * bit_fit)
    return torch.stack(losses).mean()


def loss_for_batch(
    model: PredictiveMeaningLM,
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    vocab_logits, frame_logits, states = model(x, return_states=True)
    if states is None:
        raise AssertionError("predictive objective requires per-step states")
    ce = F.cross_entropy(vocab_logits.flatten(0, 1), y.flatten())
    target_frames = model.frame_table[y]
    frame_loss = F.softplus(-target_frames * frame_logits).mean()
    predictive = predictive_relation_loss(model, states, y)
    total = ce + g34.FRAME_LOSS_WEIGHT * frame_loss + PREDICTIVE_WEIGHT * predictive
    return total, {
        "ce": float(ce.detach().item()),
        "frame": float(frame_loss.detach().item()),
        "predictive": float(predictive.detach().item()),
    }


def install_experiment() -> None:
    g34.STATE_BITS = 128
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_37_LOCAL_MULTI_HORIZON_PREDICTIVE_MEANING"
    g34.EXPERIMENT_QUESTION = (
        "Does XNOR contrast against true 1/4/16-step GLIM futures create a "
        "reproducible usage-meaning axis beyond next-frame prediction alone?"
    )
    g34.VERDICT_HEADER = "GLIM3 37 - MULTI-HORIZON PREDICTIVE MEANING VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs
    g34.TinyGLIMMeaningLM = PredictiveMeaningLM
    g34.loss_for_batch = loss_for_batch


def verify_predictive_gradient(device: torch.device) -> None:
    torch.manual_seed(37099)
    table = torch.randint(0, 2, (31, g34.FRAME_BITS), device=device).mul(2).sub(1).float()
    model = PredictiveMeaningLM(table, candidate_configs()[1]).to(device)
    x = torch.randint(0, table.size(0), (4, 20), device=device)
    y = torch.randint(0, table.size(0), (4, 20), device=device)
    total, _ = loss_for_batch(model, x, y)
    total.backward()
    gradient = model.future_frame.weight.grad
    if gradient is None or not torch.isfinite(gradient).all() or gradient.abs().sum() == 0:
        raise AssertionError("multi-horizon GLIM relation did not receive finite credit")
    print("[VERIFY-37] multi-horizon binary predictive credit=PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=37000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_predictive_gradient(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["predictive_objective"] = {
            "control_horizons": [1, 1, 1],
            "candidate_horizons": list(SCHEDULE_SPANS),
            "target": "reversible GLIM 58-bit frame plus deterministic field parities",
            "positive": "true future frame XNOR agreement",
            "negative": "batch-rolled false future frame XNOR agreement",
            "inference_extra_ops": 0,
            "training_head_can_be_dropped": True,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
