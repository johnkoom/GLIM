#!/usr/bin/env python3
"""GLIM3_36: hard binary content-addressed GLIM relation memory.

GLIM3_35 showed that blindly mixing a recurrent pair state can reduce repetition
without producing a GLIM-specific semantic gain. This experiment adds the one
missing operation: selection. It stores recent context->observed-next relations
as exact binary slots and retrieves one value by XNOR/popcount/argmax.

Inference has no softmax and no weighted value blend. A soft selector exists only
as a backward surrogate during formula search; the forward path is hard integer
content addressing. The matched control always reads the most recent slot while
keeping parameters, state, and eligible operations identical.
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
DEFAULT_RESULTS = ROOT / "glim3_36_local_binary_content_address_results.json"
CODE_VERSION = "GLIM3_36_LOCAL_BINARY_CONTENT_ADDRESS_V1"

KEY_BITS = 16
VALUE_BITS = 16
SLOT_BITS = KEY_BITS + VALUE_BITS
READ_FEATURE_BITS = g34.WORD_BITS + 4 * KEY_BITS


class BinaryContentAddressCell(nn.Module):
    """FIFO relation writes with hard Hamming content reads."""

    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        if g34.STATE_BITS % SLOT_BITS != 0:
            raise ValueError("state width must contain whole key/value slots")
        self.slot_count = g34.STATE_BITS // SLOT_BITS
        if self.slot_count < 3:
            raise ValueError("content address requires one pending and two completed slots")

        self.query_word = g34.BinaryLinear(g34.WORD_BITS, KEY_BITS)
        self.query_previous = g34.BinaryLinear(KEY_BITS, KEY_BITS)
        self.query_bind = g34.BinaryLinear(KEY_BITS, KEY_BITS)
        self.value_word = g34.BinaryLinear(g34.WORD_BITS, VALUE_BITS)
        self.read = g34.BinaryLinear(READ_FEATURE_BITS, g34.STATE_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, g34.STATE_BITS, device=device)

    def _selector(self, scores: torch.Tensor) -> torch.Tensor:
        if not self.config.error_read:
            selector = torch.zeros_like(scores)
            selector[:, 0] = 1.0
            return selector
        hard = F.one_hot(scores.argmax(dim=-1), scores.size(-1)).to(scores.dtype)
        soft = torch.softmax(scores / math.sqrt(KEY_BITS), dim=-1)
        return soft + (hard - soft).detach()

    def forward(
        self,
        word: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        slots = state.view(state.size(0), self.slot_count, SLOT_BITS)
        old_pending_key = slots[:, 0, :KEY_BITS]

        word_key = g34.hard_sign(self.query_word(word))
        key_bind = g34.binary_product(
            word_key,
            torch.roll(old_pending_key, self.config.rotation, dims=-1),
        )
        query = g34.hard_sign(
            (
                word_key
                + self.query_previous(old_pending_key)
                + self.query_bind(key_bind)
            )
            / math.sqrt(3.0)
        )
        current_value = g34.hard_sign(self.value_word(word))

        new_pending = torch.cat((query, current_value), dim=-1)
        completed = torch.cat((old_pending_key, current_value), dim=-1)
        new_slots = torch.cat(
            (
                new_pending[:, None, :],
                completed[:, None, :],
                slots[:, 1:-1, :],
            ),
            dim=1,
        )

        keys = new_slots[:, 1:, :KEY_BITS]
        values = new_slots[:, 1:, KEY_BITS:]
        matches = g34.binary_product(query[:, None, :], keys)
        scores = matches.sum(dim=-1)
        selector = self._selector(scores)
        retrieved = (selector[:, :, None] * values).sum(dim=1)
        relation = g34.binary_product(query, retrieved)

        read_features = torch.cat(
            (word, query, current_value, retrieved, relation),
            dim=-1,
        )
        read = g34.hard_sign(self.read(read_features))
        next_state = new_slots.reshape(state.size(0), g34.STATE_BITS)
        return next_state, read, {
            "relation": relation,
            "error": key_bind,
            "scores": scores,
            "selected": selector.argmax(dim=-1),
        }

    def eligible_ops(self) -> int:
        completed_slots = self.slot_count - 1
        return (
            g34.WORD_BITS * KEY_BITS
            + 2 * KEY_BITS * KEY_BITS
            + g34.WORD_BITS * VALUE_BITS
            + completed_slots * KEY_BITS
            + READ_FEATURE_BITS * g34.STATE_BITS
            + 2 * KEY_BITS
        )


def build_cell(config: g34.CellConfig) -> nn.Module:
    if config.name == "direct_xnor" or config.family == "binary_content_address":
        return BinaryContentAddressCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "binary_content_address",
            rotation=3,
            error_read=False,
        ),
        g34.CellConfig(
            "binary_content_address",
            "binary_content_address",
            rotation=3,
            error_read=True,
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = 256
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_36_LOCAL_BINARY_CONTENT_ADDRESS_FOUNDRY"
    g34.EXPERIMENT_QUESTION = (
        "Does hard XNOR/popcount selection over exact GLIM relation slots beat "
        "an otherwise identical most-recent read?"
    )
    g34.VERDICT_HEADER = "GLIM3 36 - BINARY CONTENT ADDRESS FOUNDRY VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=36000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["forward_selector"] = {
            "similarity": "XNOR/popcount",
            "choice": "integer argmax",
            "value_blend": "none; exactly one binary value",
            "softmax_in_inference": False,
            "softmax_backward_surrogate_only": True,
            "slots": g34.STATE_BITS // SLOT_BITS,
            "state_bits": g34.STATE_BITS,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
