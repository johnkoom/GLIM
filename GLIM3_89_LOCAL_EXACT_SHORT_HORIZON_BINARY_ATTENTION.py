#!/usr/bin/env python3
"""GLIM3_89: exact 4/16-horizon GLIM binary attention.

Prior binary-attention branches compressed context into 24-bit keys and 8-bit
values over only seven completed events. GLIM3_29-31 instead established exact
64-bit t-4/t-16 direct relations as the surviving language anchor. This test
stores sixteen exact GLIM words and uses one learned binary gate to multiplex
the aligned t-4 or t-16 relation per bit. The matched control scrambles only the
t-16 coordinates by one fixed rotation. No softmax or float inference exists.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_89_local_exact_short_horizon_attention_results.json"
CODE_VERSION = "GLIM3_89_LOCAL_EXACT_SHORT_HORIZON_ATTENTION_V1"
HISTORY = 16
STATE_BITS = HISTORY * g34.WORD_BITS
READ_BITS = 2 * g34.WORD_BITS
BASE_MODEL = g34.TinyGLIMMeaningLM


class ExactShortHorizonAttentionCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.geometry_gate = g34.BinaryLinear(g34.WORD_BITS, g34.WORD_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, STATE_BITS, device=device)

    @staticmethod
    def _mux(
        gate: torch.Tensor, short: torch.Tensor, long: torch.Tensor
    ) -> torch.Tensor:
        return 0.5 * ((1.0 - gate) * short + (1.0 + gate) * long)

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        history = state.view(state.size(0), HISTORY, g34.WORD_BITS)
        memory4 = history[:, 3]
        memory16 = history[:, 15]
        relation4 = g34.binary_product(word, memory4)
        relation16 = g34.binary_product(word, memory16)
        long_relation = (
            relation16
            if self.config.second_round
            else torch.roll(relation16, 1, dims=-1)
        )
        agreement = g34.binary_product(relation4, long_relation)
        gate = g34.hard_sign(self.geometry_gate(agreement))
        selected_relation = self._mux(gate, relation4, long_relation)
        read = torch.cat((word, selected_relation), dim=-1)
        next_history = torch.cat((word[:, None, :], history[:, :-1]), dim=1)
        next_state = next_history.reshape(state.size(0), STATE_BITS)
        return next_state, read, {
            "relation": selected_relation,
            "error": agreement,
            "relation4": relation4,
            "relation16": relation16,
            "gate_positive": (gate > 0).float().mean(),
            "horizon_disagreement": (relation4 != long_relation).float().mean(),
        }

    def eligible_ops(self) -> int:
        return g34.WORD_BITS * g34.WORD_BITS + 3 * g34.WORD_BITS


class ExactShortHorizonLM(BASE_MODEL):
    def __init__(self, frame_table: torch.Tensor, config: g34.CellConfig) -> None:
        super().__init__(frame_table, config)
        self.output = g34.BinaryLinear(READ_BITS, g34.FRAME_BITS)

    def eligible_xnor_ops(self) -> int:
        return (
            int(self.cell.eligible_ops())
            + READ_BITS * g34.FRAME_BITS
            + self.frame_table.size(0) * g34.FRAME_BITS
        )


def build_cell(config: g34.CellConfig) -> ExactShortHorizonAttentionCell:
    if config.name == "direct_xnor" or config.family == "exact_short_attention":
        return ExactShortHorizonAttentionCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "exact_short_attention",
            rotation=3,
            second_round=False,
        ),
        g34.CellConfig(
            "exact_short_horizon_attention",
            "exact_short_attention",
            rotation=3,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = STATE_BITS
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_89_LOCAL_EXACT_SHORT_HORIZON_ATTENTION"
    g34.EXPERIMENT_QUESTION = (
        "Does feature-wise binary selection between exact aligned t-4/t-16 "
        "GLIM relations create meaning beyond a scrambled-long control?"
    )
    g34.VERDICT_HEADER = "GLIM3 89 - EXACT SHORT HORIZON ATTENTION VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs
    g34.TinyGLIMMeaningLM = ExactShortHorizonLM


def verify_exact_short_attention(device: torch.device) -> None:
    torch.manual_seed(89099)
    control = ExactShortHorizonAttentionCell(candidate_configs()[0]).to(device)
    candidate = ExactShortHorizonAttentionCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in XNOR-eligible operations")

    generator = torch.Generator(device=device).manual_seed(89100)
    state = candidate.initial(32, device)
    word = None
    words = []
    for _ in range(HISTORY + 2):
        word = torch.randint(
            0, 2, (32, g34.WORD_BITS), generator=generator, device=device
        ).mul(2).sub(1).float()
        words.append(word)
        state, _, _ = candidate(word, state)
    if word is None:
        raise AssertionError("synthetic sequence was empty")
    control_state, control_read, control_debug = control(word, state)
    candidate_state, read, candidate_debug = candidate(word, state)
    if not torch.equal(control_state, candidate_state):
        raise AssertionError("read rule changed exact 16-frame ring state")
    history = state.view(state.size(0), HISTORY, g34.WORD_BITS)
    expected4 = g34.binary_product(word, history[:, 3])
    expected16 = g34.binary_product(word, history[:, 15])
    if not torch.equal(candidate_debug["relation4"], expected4):
        raise AssertionError("candidate lost exact t-4 GLIM relation")
    if not torch.equal(candidate_debug["relation16"], expected16):
        raise AssertionError("candidate lost exact t-16 GLIM relation")
    if torch.equal(control_read, read):
        raise AssertionError("aligned and scrambled-long reads never differ")
    if not torch.all(read.abs() == 1) or read.size(-1) != READ_BITS:
        raise AssertionError("short-horizon read escaped binary width")
    loss = read.float().square().mean()
    loss.backward()
    gate_gradient = candidate.geometry_gate.weight.grad
    if gate_gradient is None or torch.count_nonzero(gate_gradient) == 0:
        raise AssertionError("horizon gate received no learning credit")
    print(
        "[VERIFY-89] exact 16-frame ring, t-4/t-16 relations, matched work, "
        "binary mux, and gate credit PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=89000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_exact_short_attention(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["exact_short_horizon_attention"] = {
            "control": "t-4 relation vs coordinate-rotated t-16 relation",
            "candidate": "aligned exact t-4 vs t-16 GLIM relation",
            "history_frames": HISTORY,
            "frame_bits": g34.WORD_BITS,
            "read_bits": READ_BITS,
            "inference_softmax": False,
            "inference_weighted_value_blend": False,
            "selection": "learned 1-bit feature-wise horizon mux",
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
