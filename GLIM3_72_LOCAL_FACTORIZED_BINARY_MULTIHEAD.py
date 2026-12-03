#!/usr/bin/env python3
"""GLIM3_72: factorized hard binary multi-head event selection.

Question:
    Does splitting one 24-bit binary relation key into three independent 8-bit
    heads retrieve complementary usage events better than one 24-bit head?
Invariant:
    Total key bits, value bits, FIFO slots, recurrent state, projections,
    parameters, XNOR/popcount work, read width, data, seeds, and training are
    matched. Control repeats one selected value across three lanes; candidate
    lets each key subspace select its own value.
Claim boundary:
    Forward inference uses hard integer argmax and binary lanes. Soft selectors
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
DEFAULT_RESULTS = ROOT / "glim3_72_local_factorized_binary_multihead_results.json"
CODE_VERSION = "GLIM3_72_LOCAL_FACTORIZED_BINARY_MULTIHEAD_V1"

HEADS = 3
HEAD_KEY_BITS = 8
KEY_BITS = HEADS * HEAD_KEY_BITS
VALUE_BITS = 8
SLOT_BITS = KEY_BITS + VALUE_BITS
STATE_BITS = 256
READ_FEATURE_BITS = (
    g34.WORD_BITS
    + KEY_BITS
    + VALUE_BITS
    + HEADS * VALUE_BITS
    + HEADS * HEAD_KEY_BITS
)


class FactorizedBinaryMultiheadCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        if STATE_BITS % SLOT_BITS != 0:
            raise ValueError("state width must contain whole multi-head slots")
        self.slot_count = STATE_BITS // SLOT_BITS
        self.query_word = g34.BinaryLinear(g34.WORD_BITS, KEY_BITS)
        self.query_previous = g34.BinaryLinear(KEY_BITS, KEY_BITS)
        self.query_bind = g34.BinaryLinear(KEY_BITS, KEY_BITS)
        self.value_word = g34.BinaryLinear(g34.WORD_BITS, VALUE_BITS)
        self.read = g34.BinaryLinear(READ_FEATURE_BITS, STATE_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, STATE_BITS, device=device)

    @staticmethod
    def _ste_lane(hard: torch.Tensor, soft: torch.Tensor) -> torch.Tensor:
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
        lane = self._ste_lane(hard, soft)
        lanes = lane[:, None, :].expand(-1, HEADS, -1)
        indices = selected[:, None].expand(-1, HEADS)
        return lanes, indices

    def _factorized_heads(
        self,
        matches: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, slots, _ = matches.shape
        scores = matches.view(batch, slots, HEADS, HEAD_KEY_BITS).sum(dim=-1)
        scores = scores.transpose(1, 2)
        selected = scores.argmax(dim=-1)
        expanded_values = values[:, None, :, :].expand(-1, HEADS, -1, -1)
        hard = expanded_values.gather(
            2,
            selected[:, :, None, None].expand(-1, -1, 1, VALUE_BITS),
        ).squeeze(2)
        soft_selector = torch.softmax(scores / math.sqrt(HEAD_KEY_BITS), dim=-1)
        soft = (soft_selector[:, :, :, None] * expanded_values).sum(dim=2)
        return self._ste_lane(hard, soft), selected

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
            lanes, selected = self._factorized_heads(matches, values)
        else:
            lanes, selected = self._single_head(matches, values)
        query_heads = query.view(word.size(0), HEADS, HEAD_KEY_BITS)
        relations = g34.binary_product(query_heads, lanes)
        read_features = torch.cat(
            (
                word,
                query,
                current_value,
                lanes.reshape(word.size(0), -1),
                relations.reshape(word.size(0), -1),
            ),
            dim=-1,
        )
        if read_features.size(-1) != READ_FEATURE_BITS:
            raise AssertionError("factorized multi-head read width changed")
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
            "relation": relations.reshape(word.size(0), -1),
            "error": key_bind,
            "selected": selected,
            "retrieved_lanes": lanes,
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
            + HEADS * HEAD_KEY_BITS
        )


def build_cell(config: g34.CellConfig) -> FactorizedBinaryMultiheadCell:
    if config.name == "direct_xnor" or config.family == "factorized_multihead":
        return FactorizedBinaryMultiheadCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "factorized_multihead",
            rotation=5,
            second_round=False,
        ),
        g34.CellConfig(
            "factorized_binary_multihead",
            "factorized_multihead",
            rotation=5,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = STATE_BITS
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_72_LOCAL_FACTORIZED_BINARY_MULTIHEAD"
    g34.EXPERIMENT_QUESTION = (
        "Does 3x8-bit hard binary relation selection beat one 24-bit selector "
        "under identical total key/state/parameter/XNOR budgets?"
    )
    g34.VERDICT_HEADER = "GLIM3 72 - FACTORIZED BINARY MULTIHEAD VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_factorized_heads(device: torch.device) -> None:
    torch.manual_seed(72099)
    control = FactorizedBinaryMultiheadCell(candidate_configs()[0]).to(device)
    candidate = FactorizedBinaryMultiheadCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible operations")

    generator = torch.Generator(device=device).manual_seed(72100)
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
    if not torch.all(candidate_debug["retrieved_lanes"].abs() == 1):
        raise AssertionError("factorized lanes escaped binary values")
    if not torch.all(control_read.abs() == 1) or not torch.all(
        candidate_read.abs() == 1
    ):
        raise AssertionError("factorized read escaped binary values")
    print(
        "[VERIFY-72] matched total key/state/params/XNOR work, repeated single "
        "head control, and distinct hard binary heads PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=72000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_factorized_heads(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["factorized_binary_multihead"] = {
            "control_heads": 1,
            "candidate_heads": HEADS,
            "total_key_bits": KEY_BITS,
            "head_key_bits": HEAD_KEY_BITS,
            "value_bits_per_lane": VALUE_BITS,
            "slots": STATE_BITS // SLOT_BITS,
            "inference_softmax": False,
            "inference_weighted_value_blend": False,
            "extra_recurrent_state_bits": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
