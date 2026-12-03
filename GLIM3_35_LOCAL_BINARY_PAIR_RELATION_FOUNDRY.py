#!/usr/bin/env python3
"""GLIM3_35: explicit binary single/pair-state meaning search.

GLIM3_34 found a reproducible GLIM-code advantage in the directional relation
cell, but the monolithic 128-bit state failed the suffix-pair and repetition
gates. This experiment changes one mechanism: half of the state is reserved for
the current semantic belief and half for a recurrent relation belief. A binary
triangle update asks whether two known GLIM relations can refine a third.

The inspiration is the pair representation and triangle multiplicative update,
not AlphaFold's domain architecture. Forward operands remain reversible GLIM
frames, bipolar bits, XNOR-like products, popcount-eligible binary linears, and a
valid GLIM-frame codebook readout. Float gradients remain search scaffolding.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_35_local_binary_pair_relation_results.json"
CODE_VERSION = "GLIM3_35_LOCAL_BINARY_PAIR_RELATION_V1"

BASE_BUILD_CELL = g34.build_cell


class BinaryPairRelationCell(nn.Module):
    """64-bit single state plus 64-bit directed relation state."""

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

        if self.config.error_read:
            triangle = g34.binary_product(
                edge,
                torch.roll(pair, 2 * self.config.rotation + 1, dims=-1),
            )
        else:
            # Parameter- and path-matched control: it sees the current edge but
            # cannot compose it with the recurrent pair belief.
            triangle = torch.roll(edge, 2 * self.config.rotation + 1, dims=-1)

        next_pair = g34.hard_sign(
            (
                self.pair_memory(pair)
                + self.pair_edge(edge)
                + self.pair_triangle(triangle)
            )
            / math.sqrt(3.0)
        )
        pair_context = g34.binary_product(
            word,
            torch.roll(next_pair, self.config.rotation + 2, dims=-1),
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

        if self.config.second_round:
            recycled_edge = g34.binary_product(
                next_pair,
                torch.roll(next_single, 3 * self.config.rotation + 1, dims=-1),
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
        }

    def eligible_ops(self) -> int:
        width = g34.WORD_BITS
        total = 7 * width * width + 3 * width
        if self.config.second_round:
            total += 3 * width * width + width
        return total


def build_cell(config: g34.CellConfig) -> nn.Module:
    if config.family == "binary_pair_relation":
        return BinaryPairRelationCell(config)
    return BASE_BUILD_CELL(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig("direct_xnor", "direct_xnor", rotation=1),
        g34.CellConfig(
            "pair_split_control",
            "binary_pair_relation",
            rotation=3,
            error_read=False,
        ),
        g34.CellConfig(
            "pair_triangle",
            "binary_pair_relation",
            rotation=3,
            error_read=True,
        ),
        g34.CellConfig(
            "pair_triangle_recycle",
            "binary_pair_relation",
            rotation=3,
            error_read=True,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_35_LOCAL_BINARY_PAIR_RELATION_FOUNDRY"
    g34.EXPERIMENT_QUESTION = (
        "Does an explicit recurrent GLIM pair state, refined by binary triangle "
        "composition, improve contextual meaning without entering a phrase basin?"
    )
    g34.VERDICT_HEADER = "GLIM3 35 - BINARY PAIR RELATION FOUNDRY VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def pair_ablation(payload: dict) -> dict:
    results = payload["extended_results"]
    control = results["pair_split_control"]
    comparisons = {}
    for name in ("pair_triangle", "pair_triangle_recycle"):
        comparisons[name] = g34.compare_to_control(results[name], control)
    passed = [name for name, result in comparisons.items() if result["passed"]]
    return {
        "control": "pair_split_control",
        "comparisons": comparisons,
        "passed_candidates": passed,
        "passed": bool(passed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=160)
    parser.add_argument("--extend-steps", type=int, default=160)
    parser.add_argument("--confirm-steps", type=int, default=240)
    parser.add_argument("--seed", type=int, default=35000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    if args.self_test:
        return

    payload = g34.run(args, device)
    ablation = pair_ablation(payload)
    payload["pair_triangle_ablation"] = ablation
    base_found = payload["verdict"] == "LEARNED_BINARY_MEANING_FORMULA_FOUND"
    payload["verdict"] = (
        "GLIM_BINARY_PAIR_RELATION_FOUND"
        if base_found and ablation["passed"]
        else "NO_CONFIRMED_BINARY_PAIR_RELATION"
    )
    g34.atomic_json(args.results, payload)

    print("[35-PAIR-ABLATION]")
    for name, result in ablation["comparisons"].items():
        print(
            f"  {name}: semantic={result['semantic_margin_gain_bpc']:+.4f} "
            f"pair={result['same_suffix_pair_gain']:+.4f} "
            f"BPC-cost={result['bpc_cost']:+.4f} "
            f"repeat-cost={result['repeat4_cost']:+.4f} pass={result['passed']}"
        )
    print(f"[35-VERDICT] {payload['verdict']}")
    print(f"[35-SAVE] {args.results}")


if __name__ == "__main__":
    main()
