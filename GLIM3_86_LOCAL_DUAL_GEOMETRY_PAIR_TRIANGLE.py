#!/usr/bin/env python3
"""GLIM3_86: dual-geometry binary pair-state triangle.

GLIM3_35's global pair geometry carried semantic signal; GLIM3_85's field-local
geometry reduced repetition but lost that signal. This experiment keeps a global
relation path in both arms. The candidate adds a GLIM-slot-local relation path;
the matched control duplicates the global path. Both paths have independent
binary weights, so parameters, state, and XNOR work remain exactly matched.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_86_local_dual_geometry_pair_triangle_results.json"
CODE_VERSION = "GLIM3_86_LOCAL_DUAL_GEOMETRY_PAIR_TRIANGLE_V1"

SLOT_GROUPS = (
    tuple(range(0, 5)) + (58,),
    tuple(range(5, 21)) + (59,),
    tuple(range(21, 25)) + (60,),
    tuple(range(25, 35)) + (61,),
    tuple(range(35, 40)) + (62,),
    tuple(range(40, 58)) + (63,),
)


class DualGeometryPairTriangleCell(nn.Module):
    """64-bit single state plus 64-bit directed relation state."""

    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        width = g34.WORD_BITS

        self.pair_memory = g34.BinaryLinear(width, width)
        self.pair_edge = g34.BinaryLinear(width, width)
        self.pair_triangle_global = g34.BinaryLinear(width, width)
        self.pair_triangle_aux = g34.BinaryLinear(width, width)

        self.single_memory = g34.BinaryLinear(width, width)
        self.single_word = g34.BinaryLinear(width, width)
        self.single_pair = g34.BinaryLinear(width, width)
        self.single_context_global = g34.BinaryLinear(width, width)
        self.single_context_aux = g34.BinaryLinear(width, width)

        for shift in (-7, 5, 7, 10):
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
        return torch.roll(value, shift, dims=-1)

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
        global_triangle = g34.binary_product(
            edge,
            torch.roll(pair, 2 * self.config.rotation + 1, dims=-1),
        )
        auxiliary_triangle = g34.binary_product(
            edge,
            self._aux_rotate(pair, 2 * self.config.rotation + 1),
        )

        next_pair = g34.hard_sign(
            (
                self.pair_memory(pair)
                + self.pair_edge(edge)
                + self.pair_triangle_global(global_triangle)
                + self.pair_triangle_aux(auxiliary_triangle)
            )
            / math.sqrt(4.0)
        )
        global_context = g34.binary_product(
            word,
            torch.roll(next_pair, self.config.rotation + 2, dims=-1),
        )
        auxiliary_context = g34.binary_product(
            word,
            self._aux_rotate(next_pair, self.config.rotation + 2),
        )
        next_single = g34.hard_sign(
            (
                self.single_memory(single)
                + self.single_word(word)
                + self.single_pair(next_pair)
                + self.single_context_global(global_context)
                + self.single_context_aux(auxiliary_context)
            )
            / math.sqrt(5.0)
        )

        global_recycled = g34.binary_product(
            next_pair,
            torch.roll(next_single, 3 * self.config.rotation + 1, dims=-1),
        )
        auxiliary_recycled = g34.binary_product(
            next_pair,
            self._aux_rotate(next_single, 3 * self.config.rotation + 1),
        )
        next_pair = g34.hard_sign(
            (
                self.pair_memory(next_pair)
                + self.pair_edge(edge)
                + self.pair_triangle_global(global_recycled)
                + self.pair_triangle_aux(auxiliary_recycled)
            )
            / math.sqrt(4.0)
        )

        next_state = torch.cat((next_single, next_pair), dim=-1)
        return next_state, next_state, {
            "relation": next_pair,
            "error": edge,
            "triangle": global_triangle,
            "auxiliary_triangle": auxiliary_triangle,
            "geometry_disagreement": (
                global_triangle != auxiliary_triangle
            ).float().mean(),
        }

    def eligible_ops(self) -> int:
        width = g34.WORD_BITS
        first_round = 9 * width * width + 5 * width
        recycle = 4 * width * width + 2 * width
        return first_round + recycle


def build_cell(config: g34.CellConfig) -> nn.Module:
    if config.name == "direct_xnor" or config.family == "dual_geometry_pair":
        return DualGeometryPairTriangleCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "dual_geometry_pair",
            rotation=3,
            error_read=False,
            second_round=True,
        ),
        g34.CellConfig(
            "dual_geometry_pair_triangle",
            "dual_geometry_pair",
            rotation=3,
            error_read=True,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_86_LOCAL_DUAL_GEOMETRY_PAIR_TRIANGLE"
    g34.EXPERIMENT_QUESTION = (
        "Can parallel global and GLIM-slot pair geometries preserve the semantic "
        "signal of one and repetition resistance of the other?"
    )
    g34.VERDICT_HEADER = "GLIM3 86 - DUAL GEOMETRY PAIR TRIANGLE VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_dual_geometry_pair(device: torch.device) -> None:
    flat = [index for group in SLOT_GROUPS for index in group]
    if sorted(flat) != list(range(g34.WORD_BITS)):
        raise AssertionError("GLIM slot groups do not partition the 64-bit word")

    torch.manual_seed(86099)
    control = DualGeometryPairTriangleCell(candidate_configs()[0]).to(device)
    candidate = DualGeometryPairTriangleCell(candidate_configs()[1]).to(device)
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
        raise AssertionError("duplicated-global and GLIM-slot auxiliary paths match")

    generator = torch.Generator(device=device).manual_seed(86100)
    word = torch.randint(
        0, 2, (32, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    state = torch.randint(
        0, 2, (32, g34.STATE_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    next_state, read, _ = candidate(word, state)
    if not torch.all(next_state.abs() == 1) or not torch.equal(next_state, read):
        raise AssertionError("dual geometry pair triangle escaped bipolar recurrence")
    loss = next_state.float().square().mean()
    loss.backward()
    gradients = [p.grad for p in candidate.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise AssertionError("dual geometry pair triangle gradient is not finite")
    print(
        "[VERIFY-86] matched dual paths, reversible field-local auxiliary, "
        "bipolar pair recurrence, and finite gradients PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=160)
    parser.add_argument("--extend-steps", type=int, default=160)
    parser.add_argument("--confirm-steps", type=int, default=240)
    parser.add_argument("--seed", type=int, default=86000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_dual_geometry_pair(device)
    if args.self_test:
        return

    payload = g34.run(args, device)
    payload["dual_geometry_pair_triangle"] = {
        "slot_groups": [list(group) for group in SLOT_GROUPS],
        "shared_primary": "global whole-word relation path",
        "control_auxiliary": "second global whole-word relation path",
        "candidate_auxiliary": "reversible within-field GLIM relation path",
        "additional_state_bits": 0,
        "actual_packed_xnor": 0,
    }
    g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
