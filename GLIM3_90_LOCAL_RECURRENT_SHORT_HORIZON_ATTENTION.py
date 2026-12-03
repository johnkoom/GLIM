#!/usr/bin/env python3
"""GLIM3_90: recurrent binary body plus exact 4/16 GLIM attention.

GLIM3_89 proved an exact ring alone has no learned semantic substrate and falls
into a blank attractor. This experiment preserves a 128-bit learned binary
recurrent body and adds the sixteen-frame exact ring only as a sidecar. The read
combines recurrent meaning with a gated t-4/t-16 relation. The matched control
scrambles only t-16 coordinates. No softmax or float inference exists.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_90_local_recurrent_short_horizon_attention_results.json"
CODE_VERSION = "GLIM3_90_LOCAL_RECURRENT_SHORT_HORIZON_ATTENTION_V1"
HISTORY = 16
FAST_BITS = 128
RING_BITS = HISTORY * g34.WORD_BITS
STATE_BITS = FAST_BITS + RING_BITS
READ_BITS = FAST_BITS + g34.WORD_BITS
BASE_MODEL = g34.TinyGLIMMeaningLM


class RecurrentShortHorizonAttentionCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.current = g34.BinaryLinear(g34.WORD_BITS, FAST_BITS)
        self.memory = g34.BinaryLinear(FAST_BITS, FAST_BITS)
        self.relation = g34.BinaryLinear(g34.WORD_BITS, FAST_BITS)
        self.geometry_gate = g34.BinaryLinear(g34.WORD_BITS, g34.WORD_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        fast = torch.ones(batch, FAST_BITS, device=device)
        ring = torch.ones(batch, RING_BITS, device=device)
        return torch.cat((fast, ring), dim=-1)

    @staticmethod
    def _mux(
        gate: torch.Tensor, short: torch.Tensor, long: torch.Tensor
    ) -> torch.Tensor:
        return 0.5 * ((1.0 - gate) * short + (1.0 + gate) * long)

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        fast, flat_history = state.split((FAST_BITS, RING_BITS), dim=-1)
        fast_relation = g34.binary_product(word, fast[:, : g34.WORD_BITS])
        next_fast = g34.hard_sign(
            (
                self.current(word)
                + self.memory(fast)
                + self.relation(fast_relation)
            )
            / math.sqrt(3.0)
        )
        history = flat_history.view(state.size(0), HISTORY, g34.WORD_BITS)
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
        read = torch.cat((next_fast, selected_relation), dim=-1)
        next_history = torch.cat((word[:, None, :], history[:, :-1]), dim=1)
        next_state = torch.cat(
            (next_fast, next_history.reshape(state.size(0), RING_BITS)), dim=-1
        )
        return next_state, read, {
            "relation": selected_relation,
            "error": fast_relation,
            "relation4": relation4,
            "relation16": relation16,
            "gate_positive": (gate > 0).float().mean(),
            "horizon_disagreement": (relation4 != long_relation).float().mean(),
        }

    def eligible_ops(self) -> int:
        return (
            2 * g34.WORD_BITS * FAST_BITS
            + FAST_BITS * FAST_BITS
            + g34.WORD_BITS * g34.WORD_BITS
            + 4 * g34.WORD_BITS
        )


class RecurrentShortHorizonLM(BASE_MODEL):
    def __init__(self, frame_table: torch.Tensor, config: g34.CellConfig) -> None:
        super().__init__(frame_table, config)
        self.output = g34.BinaryLinear(READ_BITS, g34.FRAME_BITS)

    def eligible_xnor_ops(self) -> int:
        return (
            int(self.cell.eligible_ops())
            + READ_BITS * g34.FRAME_BITS
            + self.frame_table.size(0) * g34.FRAME_BITS
        )


def build_cell(config: g34.CellConfig) -> RecurrentShortHorizonAttentionCell:
    if config.name == "direct_xnor" or config.family == "recurrent_short_attention":
        return RecurrentShortHorizonAttentionCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "recurrent_short_attention",
            rotation=3,
            second_round=False,
        ),
        g34.CellConfig(
            "recurrent_short_horizon_attention",
            "recurrent_short_attention",
            rotation=3,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = STATE_BITS
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_90_LOCAL_RECURRENT_SHORT_HORIZON_ATTENTION"
    g34.EXPERIMENT_QUESTION = (
        "Does an aligned exact t-4/t-16 sidecar improve a learned recurrent "
        "binary body beyond a scrambled-long matched control?"
    )
    g34.VERDICT_HEADER = "GLIM3 90 - RECURRENT SHORT HORIZON ATTENTION VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs
    g34.TinyGLIMMeaningLM = RecurrentShortHorizonLM


def verify_recurrent_short_attention(device: torch.device) -> None:
    torch.manual_seed(90099)
    control = RecurrentShortHorizonAttentionCell(candidate_configs()[0]).to(device)
    candidate = RecurrentShortHorizonAttentionCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in XNOR-eligible operations")

    generator = torch.Generator(device=device).manual_seed(90100)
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
    fast, flat_history = state.split((FAST_BITS, RING_BITS), dim=-1)
    history = flat_history.view(state.size(0), HISTORY, g34.WORD_BITS)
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
    if torch.equal(fast, candidate_state[:, :FAST_BITS]):
        raise AssertionError("learned recurrent body did not update")
    target = torch.randint(
        0,
        2,
        read.shape,
        generator=generator,
        device=device,
    ).mul(2).sub(1).float()
    loss = (read - target).square().mean()
    loss.backward()
    gate_gradient = candidate.geometry_gate.weight.grad
    if gate_gradient is None or torch.count_nonzero(gate_gradient) == 0:
        raise AssertionError("horizon gate received no learning credit")
    recurrent_gradient = candidate.current.weight.grad
    if recurrent_gradient is None or torch.count_nonzero(recurrent_gradient) == 0:
        raise AssertionError("recurrent body received no learning credit")
    print(
        "[VERIFY-90] learned recurrent body, exact 16-frame ring, t-4/t-16 "
        "relations, matched work, binary mux, and gradient credit PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=90000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_recurrent_short_attention(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["recurrent_short_horizon_attention"] = {
            "fast_state_bits": FAST_BITS,
            "ring_frames": HISTORY,
            "ring_bits": RING_BITS,
            "read_bits": READ_BITS,
            "control": "learned recurrence plus t-4 versus rotated t-16",
            "candidate": "learned recurrence plus aligned exact t-4/t-16",
            "selection": "learned 1-bit feature-wise binary mux",
            "inference_softmax": False,
            "inference_weighted_value_blend": False,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
