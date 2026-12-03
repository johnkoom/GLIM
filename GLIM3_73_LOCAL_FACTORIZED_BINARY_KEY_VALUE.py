#!/usr/bin/env python3
"""GLIM3_73: factorized hard binary key/value multi-head memory.

Question:
    Does splitting both a 24-bit relation key and its 24-bit value into three
    independent 8-bit heads retrieve compositional usage relations better than
    one 24-bit head?
Invariant:
    Total key/value bits, FIFO slots, recurrent state, projections, parameters,
    XNOR/popcount work, read width, data, seeds, and training are matched.
Claim boundary:
    Forward inference uses hard integer argmax and binary values. Soft selectors
    are backward surrogates only. Packed XNOR execution remains zero.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_73_local_factorized_binary_key_value_results.json"
CODE_VERSION = "GLIM3_73_LOCAL_FACTORIZED_BINARY_KEY_VALUE_V1"

HEADS = 3
HEAD_BITS = 8
KEY_BITS = HEADS * HEAD_BITS
VALUE_BITS = HEADS * HEAD_BITS
SLOT_BITS = KEY_BITS + VALUE_BITS
STATE_BITS = 384
READ_FEATURE_BITS = (
    g34.WORD_BITS + KEY_BITS + VALUE_BITS + VALUE_BITS + KEY_BITS
)


class FactorizedBinaryKeyValueCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        if STATE_BITS % SLOT_BITS != 0:
            raise ValueError("state width must contain whole key/value slots")
        self.slot_count = STATE_BITS // SLOT_BITS
        self.query_word = g34.BinaryLinear(g34.WORD_BITS, KEY_BITS)
        self.query_previous = g34.BinaryLinear(KEY_BITS, KEY_BITS)
        self.query_bind = g34.BinaryLinear(KEY_BITS, KEY_BITS)
        self.value_word = g34.BinaryLinear(g34.WORD_BITS, VALUE_BITS)
        self.read = g34.BinaryLinear(READ_FEATURE_BITS, STATE_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, STATE_BITS, device=device)

    @staticmethod
    def _ste_value(hard: torch.Tensor, soft: torch.Tensor) -> torch.Tensor:
        return hard + (soft - soft.detach())

    def _single_head(
        self,
        matches: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = matches.sum(dim=-1)
        selected = scores.argmax(dim=-1)
        hard = values.gather(
            1, selected[:, None, None].expand(-1, 1, VALUE_BITS)
        ).squeeze(1)
        soft_selector = torch.softmax(scores / math.sqrt(KEY_BITS), dim=-1)
        soft = (soft_selector[:, :, None] * values).sum(dim=1)
        return self._ste_value(hard, soft), selected[:, None].expand(-1, HEADS)

    def _factorized_heads(
        self,
        matches: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, slots, _ = matches.shape
        scores = matches.view(batch, slots, HEADS, HEAD_BITS).sum(dim=-1)
        scores = scores.transpose(1, 2)
        selected = scores.argmax(dim=-1)

        value_heads = values.view(batch, slots, HEADS, HEAD_BITS)
        value_heads = value_heads.permute(0, 2, 1, 3)
        hard = value_heads.gather(
            2,
            selected[:, :, None, None].expand(-1, -1, 1, HEAD_BITS),
        ).squeeze(2)
        soft_selector = torch.softmax(scores / math.sqrt(HEAD_BITS), dim=-1)
        soft = (soft_selector[:, :, :, None] * value_heads).sum(dim=2)
        retrieved = self._ste_value(hard, soft)
        return retrieved.reshape(batch, VALUE_BITS), selected

    def forward(self, word: torch.Tensor, state: torch.Tensor):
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
        if self.config.second_round:
            retrieved, selected = self._factorized_heads(matches, values)
        else:
            retrieved, selected = self._single_head(matches, values)
        relations = g34.binary_product(query, retrieved)
        read_features = torch.cat(
            (word, query, current_value, retrieved, relations), dim=-1
        )
        if read_features.size(-1) != READ_FEATURE_BITS:
            raise AssertionError("factorized key/value read width changed")
        read = g34.hard_sign(self.read(read_features))
        next_state = new_slots.reshape(state.size(0), STATE_BITS)
        pairwise_difference = torch.stack(
            [
                (selected[:, left] != selected[:, right]).float().mean()
                for left in range(HEADS)
                for right in range(left + 1, HEADS)
            ]
        ).mean()
        return next_state, read, {
            "relation": relations,
            "error": key_bind,
            "selected": selected,
            "retrieved_value": retrieved,
            "head_pairwise_difference": pairwise_difference,
        }

    def eligible_ops(self) -> int:
        completed_slots = self.slot_count - 1
        return (
            g34.WORD_BITS * KEY_BITS
            + 2 * KEY_BITS * KEY_BITS
            + g34.WORD_BITS * VALUE_BITS
            + completed_slots * KEY_BITS
            + READ_FEATURE_BITS * STATE_BITS
            + KEY_BITS
        )


def build_cell(config: g34.CellConfig) -> FactorizedBinaryKeyValueCell:
    if config.name == "direct_xnor" or config.family == "factorized_key_value":
        return FactorizedBinaryKeyValueCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "factorized_key_value",
            rotation=5,
            second_round=False,
        ),
        g34.CellConfig(
            "factorized_binary_key_value",
            "factorized_key_value",
            rotation=5,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = STATE_BITS
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_73_LOCAL_FACTORIZED_BINARY_KEY_VALUE"
    g34.EXPERIMENT_QUESTION = (
        "Does 3x8-bit hard binary key/value retrieval beat one 24-bit head "
        "under identical total key/value/state/parameter/XNOR budgets?"
    )
    g34.VERDICT_HEADER = "GLIM3 73 - FACTORIZED BINARY KEY/VALUE VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_factorized_key_value(device: torch.device) -> None:
    torch.manual_seed(73099)
    control = FactorizedBinaryKeyValueCell(candidate_configs()[0]).to(device)
    candidate = FactorizedBinaryKeyValueCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible operations")

    generator = torch.Generator(device=device).manual_seed(73100)
    state = candidate.initial(32, device)
    word = None
    for _ in range(10):
        word = torch.randint(
            0, 2, (32, g34.WORD_BITS), generator=generator, device=device
        ).mul(2).sub(1).float()
        state, _, _ = candidate(word, state)
    if word is None:
        raise AssertionError("synthetic sequence was empty")
    control_state, control_read, control_debug = control(word, state)
    candidate_state, candidate_read, candidate_debug = candidate(word, state)
    if not torch.equal(control_state, candidate_state):
        raise AssertionError("head factorization changed exact FIFO state")
    if float(control_debug["head_pairwise_difference"]) != 0.0:
        raise AssertionError("single-head control did not repeat its selection")
    if float(candidate_debug["head_pairwise_difference"]) <= 0.0:
        raise AssertionError("factorized heads never selected different events")
    if not torch.all(candidate_debug["retrieved_value"].abs() == 1):
        raise AssertionError("factorized values escaped binary states")
    if not torch.all(control_read.abs() == 1) or not torch.all(
        candidate_read.abs() == 1
    ):
        raise AssertionError("factorized read escaped binary values")
    print(
        "[VERIFY-73] matched key/value/state/params/XNOR work, single-head "
        "control, and distinct hard binary key/value heads PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=73000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_factorized_key_value(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["factorized_binary_key_value"] = {
            "control_heads": 1,
            "candidate_heads": HEADS,
            "total_key_bits": KEY_BITS,
            "total_value_bits": VALUE_BITS,
            "head_key_value_bits": HEAD_BITS,
            "slots": STATE_BITS // SLOT_BITS,
            "inference_softmax": False,
            "inference_weighted_value_blend": False,
            "extra_recurrent_state_bits": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
