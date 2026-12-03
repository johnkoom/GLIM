#!/usr/bin/env python3
"""GLIM3_65: weak slot relation into a full binary semantic state.

GLIM3_64 exposed the raw current word to the output and reduced semantic state
capacity, causing an immediate short cycle. This formula keeps a 128-bit
semantic recurrence and stores the previous 64-bit GLIM word only as a binary
sidecar. Slot-aligned relations enter the semantic recurrence at dyadic 1/4
strength; the output never reads the sidecar directly.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_65_local_slot_relation_sidecar_results.json"
CODE_VERSION = "GLIM3_65_LOCAL_SLOT_RELATION_SIDECAR_V1"
SIDECAR_BITS = g34.WORD_BITS
SEMANTIC_BITS = g34.STATE_BITS
TOTAL_STATE_BITS = SIDECAR_BITS + SEMANTIC_BITS
SLOT_SCALE = 0.25

SLOT_GROUPS = (
    tuple(range(0, 5)) + (58,),
    tuple(range(5, 21)) + (59,),
    tuple(range(21, 25)) + (60,),
    tuple(range(25, 35)) + (61,),
    tuple(range(35, 40)) + (62,),
    tuple(range(40, 58)) + (63,),
)


class SlotRelationSidecarCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.content = g34.BinaryLinear(g34.WORD_BITS, SEMANTIC_BITS)
        self.memory = g34.BinaryLinear(SEMANTIC_BITS, SEMANTIC_BITS)
        self.direct_relation = g34.BinaryLinear(
            g34.WORD_BITS, SEMANTIC_BITS
        )
        self.slot_transforms = nn.ModuleList(
            [
                g34.BinaryLinear(len(group), 2 * len(group))
                for group in SLOT_GROUPS
            ]
        )

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, TOTAL_STATE_BITS, device=device)

    @staticmethod
    def _slot(value: torch.Tensor, group: tuple[int, ...]) -> torch.Tensor:
        index = torch.as_tensor(group, device=value.device, dtype=torch.long)
        return value.index_select(-1, index)

    def _slot_message(self, source: torch.Tensor) -> torch.Tensor:
        messages = []
        for group, transform in zip(SLOT_GROUPS, self.slot_transforms):
            messages.append(g34.hard_sign(transform(self._slot(source, group))))
        message = torch.cat(messages, dim=-1)
        if message.size(-1) != SEMANTIC_BITS:
            raise AssertionError("slot message no longer fills semantic state")
        return message

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        last_word = state[:, :SIDECAR_BITS]
        semantic = state[:, SIDECAR_BITS:]
        relation = g34.binary_product(word, last_word)
        source = relation if self.config.second_round else word
        slot_message = self._slot_message(source)
        divisor = math.sqrt(3.0 + SLOT_SCALE * SLOT_SCALE)
        next_semantic = g34.hard_sign(
            (
                self.content(word)
                + self.memory(semantic)
                + self.direct_relation(relation)
                + SLOT_SCALE * slot_message
            )
            / divisor
        )
        next_state = torch.cat((word, next_semantic), dim=-1)
        return next_state, next_semantic, {
            "relation": relation,
            "error": slot_message,
            "slot_message_positive": (slot_message > 0).float().mean(),
            "slot_message_unique": torch.unique(
                slot_message.detach(), dim=0
            ).size(0)
            / max(slot_message.size(0), 1),
        }

    def eligible_ops(self) -> int:
        slot_ops = sum(2 * len(group) ** 2 for group in SLOT_GROUPS)
        return (
            2 * g34.WORD_BITS * SEMANTIC_BITS
            + SEMANTIC_BITS * SEMANTIC_BITS
            + slot_ops
        )


def build_cell(config: g34.CellConfig) -> SlotRelationSidecarCell:
    if config.name == "direct_xnor" or config.family == "slot_relation_sidecar":
        return SlotRelationSidecarCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "slot_relation_sidecar",
            rotation=1,
            second_round=False,
        ),
        g34.CellConfig(
            "slot_relation_sidecar",
            "slot_relation_sidecar",
            rotation=1,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_65_LOCAL_SLOT_RELATION_SIDECAR"
    g34.EXPERIMENT_QUESTION = (
        "Does a weak GLIM-slot relation sidecar improve continuation meaning "
        "without exposing raw form to output or reducing semantic state capacity?"
    )
    g34.VERDICT_HEADER = "GLIM3 65 - SLOT RELATION SIDECAR VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def _correct_state_reporting(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "state_bits_per_stream":
                value[key] = TOTAL_STATE_BITS
            else:
                _correct_state_reporting(item)
    elif isinstance(value, list):
        for item in value:
            _correct_state_reporting(item)


def verify_sidecar_formula(device: torch.device) -> None:
    flat = [index for group in SLOT_GROUPS for index in group]
    if sorted(flat) != list(range(g34.WORD_BITS)):
        raise AssertionError("slot groups do not partition the GLIM word")
    if sum(2 * len(group) ** 2 for group in SLOT_GROUPS) != 1_736:
        raise AssertionError("registered slot operation count changed")

    torch.manual_seed(65099)
    control = SlotRelationSidecarCell(candidate_configs()[0]).to(device)
    candidate = SlotRelationSidecarCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible operations")

    generator = torch.Generator(device=device).manual_seed(65100)
    word = torch.randint(
        0, 2, (32, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    state = candidate.initial(32, device)
    next_state, read, debug = candidate(word, state)
    if next_state.shape[-1] != TOTAL_STATE_BITS or read.shape[-1] != SEMANTIC_BITS:
        raise AssertionError("sidecar/read dimensions changed")
    if not torch.equal(next_state[:, :SIDECAR_BITS], word):
        raise AssertionError("sidecar did not preserve the current GLIM word")
    if not torch.all(next_state.abs() == 1) or not torch.all(read.abs() == 1):
        raise AssertionError("sidecar recurrence escaped bipolar state")
    if float(debug["slot_message_unique"]) < 0.50:
        raise AssertionError("slot relation collapsed synthetic identities")
    print(
        "[VERIFY-65] 192-bit sidecar state, 128-bit semantic read, matched "
        "params/ops, and slot identity preservation PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=65000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_sidecar_formula(device)
    if not args.self_test:
        payload = g34.run(args, device)
        _correct_state_reporting(payload)
        payload["slot_relation_sidecar"] = {
            "sidecar_bits": SIDECAR_BITS,
            "semantic_state_bits": SEMANTIC_BITS,
            "total_state_bits": TOTAL_STATE_BITS,
            "slot_projection_xnor": 1_736,
            "slot_scale": SLOT_SCALE,
            "raw_sidecar_visible_to_output": False,
            "dense_relation_gate": False,
            "prototype_bottleneck_bits": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
