#!/usr/bin/env python3
"""GLIM3_64: slot-factorized GLIM relation with a fixed binary butterfly.

The recurrent state explicitly preserves the current 64-bit GLIM word in one
half and a learned 64-bit semantic state in the other. Six reversible GLIM
fields are transformed only within their own boundaries. A parameter-free
XNOR butterfly composes the six field messages without a dense gate or a
prototype bottleneck.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_64_local_slot_relation_butterfly_results.json"
CODE_VERSION = "GLIM3_64_LOCAL_SLOT_RELATION_BUTTERFLY_V1"

# The first 58 positions are the reversible frame. Positions 58:64 are the
# six field parities emitted by TinyGLIMMeaningLM.encode_frame.
SLOT_GROUPS = (
    tuple(range(0, 5)) + (58,),
    tuple(range(5, 21)) + (59,),
    tuple(range(21, 25)) + (60,),
    tuple(range(25, 35)) + (61,),
    tuple(range(35, 40)) + (62,),
    tuple(range(40, 58)) + (63,),
)
BUTTERFLY_ROTATION = 11


class SlotRelationButterflyCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.content = g34.BinaryLinear(g34.WORD_BITS, g34.WORD_BITS)
        self.memory = g34.BinaryLinear(g34.WORD_BITS, g34.WORD_BITS)
        self.slot_transforms = nn.ModuleList(
            [g34.BinaryLinear(len(group), len(group)) for group in SLOT_GROUPS]
        )

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, g34.STATE_BITS, device=device)

    @staticmethod
    def _slot(value: torch.Tensor, group: tuple[int, ...]) -> torch.Tensor:
        index = torch.as_tensor(group, device=value.device, dtype=torch.long)
        return value.index_select(-1, index)

    def _slot_message(self, source: torch.Tensor) -> torch.Tensor:
        messages = []
        for group, transform in zip(SLOT_GROUPS, self.slot_transforms):
            messages.append(g34.hard_sign(transform(self._slot(source, group))))
        return torch.cat(messages, dim=-1)

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        last_word, semantic = state.chunk(2, dim=-1)
        relation = g34.binary_product(word, last_word)
        source = relation if self.config.second_round else word
        slot_message = self._slot_message(source)
        butterfly = g34.binary_product(
            slot_message,
            torch.roll(slot_message, BUTTERFLY_ROTATION, dims=-1),
        )
        next_semantic = g34.hard_sign(
            (
                self.content(word)
                + self.memory(semantic)
                + slot_message
                + butterfly
            )
            / math.sqrt(4.0)
        )
        next_state = torch.cat((word, next_semantic), dim=-1)
        return next_state, next_state, {
            "relation": relation,
            "error": butterfly,
            "slot_message_positive": (slot_message > 0).float().mean(),
            "slot_message_unique": torch.unique(
                slot_message.detach(), dim=0
            ).size(0)
            / max(slot_message.size(0), 1),
        }

    def eligible_ops(self) -> int:
        slot_ops = sum(len(group) ** 2 for group in SLOT_GROUPS)
        return 2 * g34.WORD_BITS * g34.WORD_BITS + slot_ops


def build_cell(config: g34.CellConfig) -> SlotRelationButterflyCell:
    if config.name == "direct_xnor" or config.family == "slot_relation_butterfly":
        return SlotRelationButterflyCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "slot_relation_butterfly",
            rotation=BUTTERFLY_ROTATION,
            second_round=False,
        ),
        g34.CellConfig(
            "slot_relation_butterfly",
            "slot_relation_butterfly",
            rotation=BUTTERFLY_ROTATION,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_64_LOCAL_SLOT_RELATION_BUTTERFLY"
    g34.EXPERIMENT_QUESTION = (
        "Does a field-preserving GLIM relation recurrence create reproducible "
        "continuation meaning that disappears when the GLIM codebook is permuted?"
    )
    g34.VERDICT_HEADER = "GLIM3 64 - SLOT RELATION BUTTERFLY VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_slot_formula(device: torch.device) -> None:
    flat = [index for group in SLOT_GROUPS for index in group]
    if sorted(flat) != list(range(g34.WORD_BITS)) or len(set(flat)) != g34.WORD_BITS:
        raise AssertionError("slot groups do not partition the 64-bit GLIM word")
    if sum(len(group) ** 2 for group in SLOT_GROUPS) != 868:
        raise AssertionError("registered slot operation count changed")

    torch.manual_seed(64099)
    control = SlotRelationButterflyCell(candidate_configs()[0]).to(device)
    candidate = SlotRelationButterflyCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible operations")

    generator = torch.Generator(device=device).manual_seed(64100)
    word = torch.randint(
        0, 2, (32, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    state = control.initial(32, device)
    next_state, read, debug = candidate(word, state)
    if not torch.equal(next_state[:, : g34.WORD_BITS], word):
        raise AssertionError("raw GLIM word was not preserved in recurrent state")
    if not torch.all(next_state.abs() == 1) or not torch.equal(next_state, read):
        raise AssertionError("slot recurrence escaped bipolar state")
    if float(debug["slot_message_unique"]) < 0.50:
        raise AssertionError("slot messages collapsed synthetic identities")
    print(
        "[VERIFY-64] exact slot partition, raw-frame preservation, matched "
        "params/ops, and bipolar recurrence PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=64000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_slot_formula(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["slot_relation"] = {
            "groups": [list(group) for group in SLOT_GROUPS],
            "slot_projection_xnor": 868,
            "butterfly_rotation": BUTTERFLY_ROTATION,
            "raw_glim_bits_preserved_in_state": g34.WORD_BITS,
            "semantic_state_bits": g34.WORD_BITS,
            "dense_relation_gate": False,
            "prototype_bottleneck_bits": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
