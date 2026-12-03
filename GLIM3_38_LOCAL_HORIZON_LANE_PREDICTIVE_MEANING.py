#!/usr/bin/env python3
"""GLIM3_38: disjoint GLIM-bit lanes for multi-horizon prediction.

GLIM3_37 asked the same 64 prediction bits to match different frames at
1/4/16-token horizons. Those targets are normally incompatible. This single
variable follow-up preserves the model, parameter count, training head, and
inference path while assigning disjoint 32/16/16-bit lanes to the three
horizons.

Each lane is a deterministic bipolar product of the complete reversible GLIM
word. No token embedding, learned float target, softmax attention, or dense
semantic projection is introduced. The auxiliary prediction head is used only
during training and can be removed at inference.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_38_local_horizon_lane_predictive_results.json"
CODE_VERSION = "GLIM3_38_LOCAL_HORIZON_LANE_PREDICTIVE_V1"

PREDICTIVE_WEIGHT = 0.35
CONTRAST_SCALE = 4.0
LANE_SPECS = (
    ("local", 0, 32, 1),
    ("phrase", 32, 48, 4),
    ("topic", 48, 64, 16),
)

BASE_MODEL = g34.TinyGLIMMeaningLM


class HorizonLaneMeaningLM(BASE_MODEL):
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
            "horizon_lane_predictive",
            "predictive_directional",
            rotation=1,
            second_round=True,
        ),
    ]


def compile_horizon_lanes(word: torch.Tensor) -> torch.Tensor:
    """Fold all 64 GLIM bits into fixed 32/16/16 bipolar relation codes."""
    if word.size(-1) != 64:
        raise AssertionError(f"expected a 64-bit GLIM word, got {word.size(-1)}")

    local = g34.binary_product(word[..., :32], word[..., 32:64])
    phrase = g34.binary_product(
        g34.binary_product(word[..., 0:16], word[..., 16:32]),
        g34.binary_product(word[..., 32:48], word[..., 48:64]),
    )
    indices = torch.arange(16, device=word.device)
    topic = word[..., indices]
    for offset in (7, 23, 41):
        topic = g34.binary_product(topic, word[..., (indices + offset) % 64])
    return torch.cat((local, phrase, topic), dim=-1)


def lane_objective(
    raw_prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    prediction = g34.hard_sign(raw_prediction)
    foil = target.roll(shifts=1, dims=0)
    positive = g34.binary_product(prediction, target).mean(dim=-1)
    negative = g34.binary_product(prediction, foil).mean(dim=-1)
    contrastive = F.softplus(-CONTRAST_SCALE * (positive - negative)).mean()
    bit_fit = F.softplus(-target * raw_prediction).mean()
    return contrastive + 0.25 * bit_fit


def predictive_relation_loss(
    model: HorizonLaneMeaningLM,
    states: torch.Tensor,
    y: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    multi_horizon = model.config.second_round
    sequence = states.size(1)
    losses = []
    components = {}
    for name, low, high, span in LANE_SPECS:
        usable = sequence - span + 1
        context = states[:, :usable]
        target_offset = span - 1 if multi_horizon else 0
        target_ids = y[:, target_offset : target_offset + usable]
        target_word = model.encode_frame(model.frame_table[target_ids])
        target_lane = compile_horizon_lanes(target_word)[..., low:high]
        raw_lane = model.future_frame(context)[..., low:high]
        loss = lane_objective(raw_lane, target_lane)
        losses.append(loss)
        components[name] = loss
    return torch.stack(losses).mean(), components


def loss_for_batch(
    model: HorizonLaneMeaningLM,
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    vocab_logits, frame_logits, states = model(x, return_states=True)
    if states is None:
        raise AssertionError("horizon-lane objective requires per-step states")
    ce = F.cross_entropy(vocab_logits.flatten(0, 1), y.flatten())
    target_frames = model.frame_table[y]
    frame_loss = F.softplus(-target_frames * frame_logits).mean()
    predictive, lanes = predictive_relation_loss(model, states, y)
    total = ce + g34.FRAME_LOSS_WEIGHT * frame_loss + PREDICTIVE_WEIGHT * predictive
    return total, {
        "ce": float(ce.detach().item()),
        "frame": float(frame_loss.detach().item()),
        "predictive": float(predictive.detach().item()),
        "predictive_local": float(lanes["local"].detach().item()),
        "predictive_phrase": float(lanes["phrase"].detach().item()),
        "predictive_topic": float(lanes["topic"].detach().item()),
    }


def install_experiment() -> None:
    g34.STATE_BITS = 128
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_38_LOCAL_HORIZON_LANE_PREDICTIVE_MEANING"
    g34.EXPERIMENT_QUESTION = (
        "Does separating 1/4/16-token prediction into deterministic GLIM-bit "
        "lanes remove cross-horizon credit conflict and yield reproducible meaning?"
    )
    g34.VERDICT_HEADER = "GLIM3 38 - HORIZON-LANE PREDICTIVE MEANING VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs
    g34.TinyGLIMMeaningLM = HorizonLaneMeaningLM
    g34.loss_for_batch = loss_for_batch


def unique_rows(bits: torch.Tensor) -> int:
    return int(torch.unique(bits.detach().to(torch.int8), dim=0).size(0))


def verify_lane_compiler(table: torch.Tensor) -> dict[str, int]:
    model = HorizonLaneMeaningLM(table, candidate_configs()[1]).to(table.device)
    with torch.no_grad():
        words = model.encode_frame(table)
        compiled = compile_horizon_lanes(words)
    counts = {
        "frames": int(table.size(0)),
        "local32": unique_rows(compiled[:, :32]),
        "phrase16": unique_rows(compiled[:, 32:48]),
        "topic16": unique_rows(compiled[:, 48:64]),
        "combined64": unique_rows(compiled),
    }
    if counts["combined64"] != counts["frames"]:
        raise AssertionError(f"horizon compiler aliases GLIM frames: {counts}")
    print(
        "[VERIFY-38-LANES] "
        f"frames={counts['frames']} local={counts['local32']} "
        f"phrase={counts['phrase16']} topic={counts['topic16']} "
        f"combined={counts['combined64']}"
    )
    return counts


def verify_predictive_gradient(device: torch.device) -> None:
    torch.manual_seed(38099)
    table = torch.randint(0, 2, (31, g34.FRAME_BITS), device=device).mul(2).sub(1).float()
    verify_lane_compiler(table)
    model = HorizonLaneMeaningLM(table, candidate_configs()[1]).to(device)
    x = torch.randint(0, table.size(0), (4, 20), device=device)
    y = torch.randint(0, table.size(0), (4, 20), device=device)
    total, parts = loss_for_batch(model, x, y)
    total.backward()
    gradient = model.future_frame.weight.grad
    if gradient is None or not torch.isfinite(gradient).all() or gradient.abs().sum() == 0:
        raise AssertionError("horizon-lane GLIM relation did not receive finite credit")
    if not all(math.isfinite(parts[key]) for key in parts):
        raise AssertionError("horizon-lane objective produced a non-finite metric")
    print("[VERIFY-38] disjoint horizon credit=PASS")


def cached_frame_table(path: Path, device: torch.device) -> torch.Tensor:
    with np.load(path, allow_pickle=True) as cache:
        table = torch.from_numpy(cache["frame_table"].copy()).to(device=device).float()
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=38000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    g34.verify_model(device)
    verify_predictive_gradient(device)
    if not args.self_test:
        lane_counts = verify_lane_compiler(cached_frame_table(args.cache, device))
        payload = g34.run(args, device)
        payload["horizon_lane_objective"] = {
            "control_horizons": [1, 1, 1],
            "candidate_horizons": [1, 4, 16],
            "lanes": {"local": 32, "phrase": 16, "topic": 16},
            "compiler": "fixed bipolar products over the complete 64-bit GLIM word",
            "compiler_unique_rows": lane_counts,
            "same_parameters_as_control": True,
            "same_inference_ops_as_control": True,
            "inference_extra_ops": 0,
            "training_head_can_be_dropped": True,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
