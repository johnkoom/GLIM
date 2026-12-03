#!/usr/bin/env python3
"""GLIM3_88: local next-GLIM predictive credit into binary pair state.

GLIM3_35's explicit single/pair recurrence reproduced semantic and suffix-pair
gains, but later geometry changes could not stabilize all axes. Both arms here
use exactly that same recycled global pair recurrence and the same training-only
binary next-frame predictor. The candidate lets predictor credit reshape the
64-bit pair state; the control detaches pair state before the same loss. The
inference formula and cost are therefore identical.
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
DEFAULT_RESULTS = ROOT / "glim3_88_local_pair_state_predictive_credit_results.json"
CODE_VERSION = "GLIM3_88_LOCAL_PAIR_STATE_PREDICTIVE_CREDIT_V1"

PREDICTIVE_WEIGHT = 0.12
CONTRAST_SCALE = 4.0

BASE_MODEL = g34.TinyGLIMMeaningLM


class PairStateTriangleCell(nn.Module):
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

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        single, pair = state.chunk(2, dim=-1)
        edge = g34.binary_product(word, torch.roll(single, 3, dims=-1))
        triangle = g34.binary_product(edge, torch.roll(pair, 7, dims=-1))
        next_pair = g34.hard_sign(
            (
                self.pair_memory(pair)
                + self.pair_edge(edge)
                + self.pair_triangle(triangle)
            )
            / math.sqrt(3.0)
        )
        pair_context = g34.binary_product(word, torch.roll(next_pair, 5, dims=-1))
        next_single = g34.hard_sign(
            (
                self.single_memory(single)
                + self.single_word(word)
                + self.single_pair(next_pair)
                + self.single_context(pair_context)
            )
            / math.sqrt(4.0)
        )
        recycled = g34.binary_product(next_pair, torch.roll(next_single, 10, dims=-1))
        next_pair = g34.hard_sign(
            (
                self.pair_memory(next_pair)
                + self.pair_edge(edge)
                + self.pair_triangle(recycled)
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
        return 10 * width * width + 4 * width


class PairPredictiveMeaningLM(BASE_MODEL):
    def __init__(self, frame_table: torch.Tensor, config: g34.CellConfig) -> None:
        super().__init__(frame_table, config)
        self.future_frame = g34.BinaryLinear(g34.WORD_BITS, g34.WORD_BITS)

    def eligible_xnor_ops(self) -> int:
        # The auxiliary head is discarded after training and is not inference work.
        return super().eligible_xnor_ops()


def build_cell(config: g34.CellConfig) -> nn.Module:
    if config.name == "direct_xnor" or config.family == "pair_predictive_credit":
        return PairStateTriangleCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "pair_predictive_credit",
            rotation=1,
            second_round=False,
            error_read=False,
        ),
        g34.CellConfig(
            "pair_state_predictive_credit",
            "pair_predictive_credit",
            rotation=1,
            second_round=False,
            error_read=True,
        ),
    ]


def predictive_relation_loss(
    model: PairPredictiveMeaningLM,
    states: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    pair_state = states[..., g34.WORD_BITS :]
    predictor_source = pair_state if model.config.error_read else pair_state.detach()
    target = model.encode_frame(model.frame_table[y])
    raw_prediction = model.future_frame(predictor_source)
    prediction = g34.hard_sign(raw_prediction)
    foil = target.roll(shifts=1, dims=0)
    positive = g34.binary_product(prediction, target).mean(dim=-1)
    negative = g34.binary_product(prediction, foil).mean(dim=-1)
    contrastive = F.softplus(-CONTRAST_SCALE * (positive - negative)).mean()
    bit_fit = F.softplus(-target * raw_prediction).mean()
    return contrastive + 0.25 * bit_fit


def loss_for_batch(
    model: PairPredictiveMeaningLM,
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
    g34.EXPERIMENT_NAME = "GLIM3_88_LOCAL_PAIR_STATE_PREDICTIVE_CREDIT"
    g34.EXPERIMENT_QUESTION = (
        "Does local next-frame GLIM credit into the explicit binary pair state "
        "stabilize usage meaning beyond a detached-credit control?"
    )
    g34.VERDICT_HEADER = "GLIM3 88 - PAIR STATE PREDICTIVE CREDIT VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs
    g34.TinyGLIMMeaningLM = PairPredictiveMeaningLM
    g34.loss_for_batch = loss_for_batch


def verify_predictive_gradient(device: torch.device) -> None:
    torch.manual_seed(88099)
    table = torch.randint(0, 2, (31, g34.FRAME_BITS), device=device).mul(2).sub(1).float()
    control = PairPredictiveMeaningLM(table, candidate_configs()[0]).to(device)
    candidate = PairPredictiveMeaningLM(table, candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    x = torch.randint(0, table.size(0), (4, 20), device=device)
    y = torch.randint(0, table.size(0), (4, 20), device=device)
    _, _, control_states = control(x, return_states=True)
    _, _, candidate_states = candidate(x, return_states=True)
    if control_states is None or candidate_states is None:
        raise AssertionError("pair-state trajectories were not returned")
    if not torch.equal(control_states, candidate_states):
        raise AssertionError("matched control and candidate recurrences differ")
    control_predictive = predictive_relation_loss(control, control_states, y)
    candidate_predictive = predictive_relation_loss(candidate, candidate_states, y)
    if not torch.allclose(control_predictive, candidate_predictive, atol=1e-7):
        raise AssertionError("detach control changed predictive loss value")
    control_predictive.backward()
    candidate_predictive.backward()
    control_cell_gradient = control.cell.pair_memory.weight.grad
    candidate_cell_gradient = candidate.cell.pair_memory.weight.grad
    if control_cell_gradient is not None and torch.count_nonzero(control_cell_gradient) != 0:
        raise AssertionError("detached control leaked predictive credit into pair state")
    if candidate_cell_gradient is None or torch.count_nonzero(candidate_cell_gradient) == 0:
        raise AssertionError("candidate pair state received no predictive credit")
    head_gradient = candidate.future_frame.weight.grad
    if head_gradient is None or not torch.isfinite(head_gradient).all():
        raise AssertionError("pair-state predictor gradient is not finite")
    print("[VERIFY-88] identical recurrence/loss, detached control, and direct pair-state credit PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=88000)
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
        payload["pair_state_predictive_credit"] = {
            "horizon": 1,
            "target": "reversible GLIM 58-bit frame plus deterministic field parities",
            "positive": "true future frame XNOR agreement",
            "negative": "batch-rolled false future frame XNOR agreement",
            "control_credit": "predictor only; pair state detached",
            "candidate_credit": "predictor and recurrent pair state",
            "inference_extra_ops": 0,
            "training_head_can_be_dropped": True,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
