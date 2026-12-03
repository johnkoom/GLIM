#!/usr/bin/env python3
"""GLIM3_87: gated global/GLIM geometry pair-state triangle.

GLIM3_86 showed that blindly adding global and GLIM-slot relation paths creates
late interference. This experiment uses one input-conditioned binary gate to
multiplex one geometry per bit. Both arms retain a primary global path. The
control's auxiliary is a reverse global rotation; the candidate's auxiliary is
a reversible within-GLIM-field rotation. Parameters, state, and work are matched.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_87_local_gated_geometry_pair_triangle_results.json"
CODE_VERSION = "GLIM3_87_LOCAL_GATED_GEOMETRY_PAIR_TRIANGLE_V1"

SLOT_GROUPS = (
    tuple(range(0, 5)) + (58,),
    tuple(range(5, 21)) + (59,),
    tuple(range(21, 25)) + (60,),
    tuple(range(25, 35)) + (61,),
    tuple(range(35, 40)) + (62,),
    tuple(range(40, 58)) + (63,),
)


class GatedGeometryPairTriangleCell(nn.Module):
    """64-bit single state plus 64-bit directed relation state."""

    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        width = g34.WORD_BITS

        self.pair_memory = g34.BinaryLinear(width, width)
        self.pair_edge = g34.BinaryLinear(width, width)
        self.pair_triangle = g34.BinaryLinear(width, width)
        self.geometry_gate = g34.BinaryLinear(width, width)

        self.single_memory = g34.BinaryLinear(width, width)
        self.single_word = g34.BinaryLinear(width, width)
        self.single_pair = g34.BinaryLinear(width, width)
        self.single_context = g34.BinaryLinear(width, width)

        for shift in (-10, -7, -5, 5, 7, 10):
            source = list(range(g34.WORD_BITS))
            for group in SLOT_GROUPS:
                for position, output_index in enumerate(group):
                    source[output_index] = group[(position - shift) % len(group)]
            suffix = f"neg{abs(shift)}" if shift < 0 else str(shift)
            self.register_buffer(
                f"slot_roll_index_{suffix}", torch.tensor(source, dtype=torch.long)
            )

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, g34.STATE_BITS, device=device)

    def _slot_roll(self, value: torch.Tensor, shift: int) -> torch.Tensor:
        suffix = f"neg{abs(shift)}" if shift < 0 else str(shift)
        index = getattr(self, f"slot_roll_index_{suffix}")
        return value.index_select(-1, index)

    def _aux_rotate(self, value: torch.Tensor, shift: int) -> torch.Tensor:
        if self.config.error_read:
            return self._slot_roll(value, shift)
        return torch.roll(value, -shift, dims=-1)

    @staticmethod
    def _mux(
        gate: torch.Tensor, primary: torch.Tensor, auxiliary: torch.Tensor
    ) -> torch.Tensor:
        # Exact bipolar bit mux in forward; the algebraic form carries STE credit.
        return 0.5 * ((1.0 - gate) * primary + (1.0 + gate) * auxiliary)

    def forward(
        self,
        word: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        single, pair = state.chunk(2, dim=-1)
        edge = g34.binary_product(
            word,
            torch.roll(single, self.config.rotation, dims=-1),
        )
        gate_source = g34.binary_product(word, pair)
        geometry_gate = g34.hard_sign(self.geometry_gate(gate_source))
        global_triangle = g34.binary_product(
            edge,
            torch.roll(pair, 2 * self.config.rotation + 1, dims=-1),
        )
        auxiliary_triangle = g34.binary_product(
            edge,
            self._aux_rotate(pair, 2 * self.config.rotation + 1),
        )
        triangle = self._mux(
            geometry_gate, global_triangle, auxiliary_triangle
        )

        next_pair = g34.hard_sign(
            (
                self.pair_memory(pair)
                + self.pair_edge(edge)
                + self.pair_triangle(triangle)
            )
            / math.sqrt(3.0)
        )
        global_context = g34.binary_product(
            word,
            torch.roll(next_pair, self.config.rotation + 2, dims=-1),
        )
        auxiliary_context = g34.binary_product(
            word,
            self._aux_rotate(next_pair, self.config.rotation + 2),
        )
        pair_context = self._mux(
            geometry_gate, global_context, auxiliary_context
        )
        next_single = g34.hard_sign(
            (
                self.single_memory(single)
                + self.single_word(word)
                + self.single_pair(next_pair)
                + self.single_context(pair_context)
            )
            / math.sqrt(4.0)
        )

        global_recycled = g34.binary_product(
            next_pair,
            torch.roll(next_single, 3 * self.config.rotation + 1, dims=-1),
        )
        auxiliary_recycled = g34.binary_product(
            next_pair,
            self._aux_rotate(next_single, 3 * self.config.rotation + 1),
        )
        recycled_edge = self._mux(
            geometry_gate, global_recycled, auxiliary_recycled
        )
        next_pair = g34.hard_sign(
            (
                self.pair_memory(next_pair)
                + self.pair_edge(edge)
                + self.pair_triangle(recycled_edge)
            )
            / math.sqrt(3.0)
        )

        next_state = torch.cat((next_single, next_pair), dim=-1)
        return next_state, next_state, {
            "relation": next_pair,
            "error": edge,
            "triangle": triangle,
            "geometry_gate_positive": (geometry_gate > 0).float().mean(),
            "geometry_disagreement": (
                global_triangle != auxiliary_triangle
            ).float().mean(),
        }

    def eligible_ops(self) -> int:
        width = g34.WORD_BITS
        return 11 * width * width + 8 * width


def build_cell(config: g34.CellConfig) -> nn.Module:
    if config.name == "direct_xnor" or config.family == "gated_geometry_pair":
        return GatedGeometryPairTriangleCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "gated_geometry_pair",
            rotation=3,
            error_read=False,
            second_round=True,
        ),
        g34.CellConfig(
            "gated_glim_geometry_pair",
            "gated_geometry_pair",
            rotation=3,
            error_read=True,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_87_LOCAL_GATED_GEOMETRY_PAIR_TRIANGLE"
    g34.EXPERIMENT_QUESTION = (
        "Can an input-conditioned binary mux preserve global semantic signal "
        "while selecting GLIM-slot geometry where it resists repetition?"
    )
    g34.VERDICT_HEADER = "GLIM3 87 - GATED GEOMETRY PAIR TRIANGLE VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_gated_geometry_pair(device: torch.device) -> None:
    flat = [index for group in SLOT_GROUPS for index in group]
    if sorted(flat) != list(range(g34.WORD_BITS)):
        raise AssertionError("GLIM slot groups do not partition the 64-bit word")

    torch.manual_seed(87099)
    control = GatedGeometryPairTriangleCell(candidate_configs()[0]).to(device)
    candidate = GatedGeometryPairTriangleCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible XNOR work")

    tagged = torch.arange(g34.WORD_BITS, device=device).float()[None]
    rolled = candidate._slot_roll(tagged, 7)
    restored = candidate._slot_roll(rolled, -7)
    if not torch.equal(restored, tagged):
        raise AssertionError("slot rotation is not exactly reversible")
    for group in SLOT_GROUPS:
        index = torch.as_tensor(group, device=device, dtype=torch.long)
        values = set(rolled.index_select(-1, index).flatten().tolist())
        if values != set(float(item) for item in group):
            raise AssertionError("slot rotation crossed a GLIM field boundary")
    if torch.equal(control._aux_rotate(tagged, 7), candidate._aux_rotate(tagged, 7)):
        raise AssertionError("reverse-global and GLIM-slot auxiliaries are identical")

    generator = torch.Generator(device=device).manual_seed(87100)
    word = torch.randint(
        0, 2, (32, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    state = torch.randint(
        0, 2, (32, g34.STATE_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    next_state, read, _ = candidate(word, state)
    if not torch.all(next_state.abs() == 1) or not torch.equal(next_state, read):
        raise AssertionError("gated geometry pair escaped bipolar recurrence")
    loss = next_state.float().square().mean()
    loss.backward()
    gradients = [p.grad for p in candidate.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise AssertionError("gated geometry pair gradient is not finite")
    gate_gradient = candidate.geometry_gate.weight.grad
    if gate_gradient is None or torch.count_nonzero(gate_gradient) == 0:
        raise AssertionError("binary geometry mux received no learning credit")
    print(
        "[VERIFY-87] matched active geometry muxes, reversible field-local path, "
        "bipolar pair recurrence, and finite gradients PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=160)
    parser.add_argument("--extend-steps", type=int, default=160)
    parser.add_argument("--confirm-steps", type=int, default=240)
    parser.add_argument("--seed", type=int, default=87000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_gated_geometry_pair(device)
    if args.self_test:
        return

    payload = g34.run(args, device)
    payload["gated_geometry_pair_triangle"] = {
        "slot_groups": [list(group) for group in SLOT_GROUPS],
        "primary": "forward global whole-word rotation",
        "control_auxiliary": "reverse global whole-word rotation",
        "candidate_auxiliary": "reversible within-field GLIM rotation",
        "selection": "input-conditioned 1-bit feature-wise mux",
        "additional_state_bits": 0,
        "actual_packed_xnor": 0,
    }
    g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
