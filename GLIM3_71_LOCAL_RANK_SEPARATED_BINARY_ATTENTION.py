#!/usr/bin/env python3
"""GLIM3_71: rank-separated binary multi-event attention.

GLIM3_70 showed that majority aggregation strengthens a frequency basin. This
experiment preserves the top three retrieved values as separate binary lanes
instead of blending them. The matched control repeats top-1 in all three lanes.
State, similarity work, lane width, read parameters, data, and training remain
identical. Inference uses integer top-k and binary values only.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34
import GLIM3_36_LOCAL_BINARY_CONTENT_ADDRESS_FOUNDRY as g36


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_71_local_rank_separated_attention_results.json"
CODE_VERSION = "GLIM3_71_LOCAL_RANK_SEPARATED_BINARY_ATTENTION_V1"
HEADS = 3
READ_FEATURE_BITS = (
    g34.WORD_BITS
    + g36.KEY_BITS
    + g36.VALUE_BITS
    + HEADS * g36.VALUE_BITS
    + HEADS * g36.KEY_BITS
)


class RankSeparatedBinaryAttentionCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        if g34.STATE_BITS % g36.SLOT_BITS != 0:
            raise ValueError("state width must contain whole key/value slots")
        self.slot_count = g34.STATE_BITS // g36.SLOT_BITS
        if self.slot_count - 1 < HEADS:
            raise ValueError("not enough completed slots for binary heads")
        self.query_word = g34.BinaryLinear(g34.WORD_BITS, g36.KEY_BITS)
        self.query_previous = g34.BinaryLinear(g36.KEY_BITS, g36.KEY_BITS)
        self.query_bind = g34.BinaryLinear(g36.KEY_BITS, g36.KEY_BITS)
        self.value_word = g34.BinaryLinear(g34.WORD_BITS, g36.VALUE_BITS)
        self.read = g34.BinaryLinear(READ_FEATURE_BITS, g34.STATE_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, g34.STATE_BITS, device=device)

    def _retrieve_lanes(
        self,
        scores: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ranked = scores.topk(HEADS, dim=-1).indices
        if not self.config.second_round:
            ranked = ranked[:, :1].expand(-1, HEADS)
        gather_index = ranked[:, :, None].expand(-1, -1, g36.VALUE_BITS)
        hard_values = values.gather(1, gather_index)

        # Identical soft selector in each lane supplies search gradients only.
        # The forward lanes are exactly the independently selected hard values.
        soft_selector = torch.softmax(scores / math.sqrt(g36.KEY_BITS), dim=-1)
        soft_value = (soft_selector[:, :, None] * values).sum(dim=1)
        lanes = hard_values + (
            soft_value[:, None, :] - soft_value[:, None, :].detach()
        )
        return lanes, ranked

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        slots = state.view(state.size(0), self.slot_count, g36.SLOT_BITS)
        old_pending_key = slots[:, 0, : g36.KEY_BITS]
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

        keys = new_slots[:, 1:, : g36.KEY_BITS]
        values = new_slots[:, 1:, g36.KEY_BITS :]
        matches = g34.binary_product(query[:, None, :], keys)
        scores = matches.sum(dim=-1)
        lanes, selected = self._retrieve_lanes(scores, values)
        relations = g34.binary_product(query[:, None, :], lanes)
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
            raise AssertionError("rank-separated read width changed")
        read = g34.hard_sign(self.read(read_features))
        next_state = new_slots.reshape(state.size(0), g34.STATE_BITS)
        return next_state, read, {
            "relation": relations.reshape(word.size(0), -1),
            "error": key_bind,
            "scores": scores,
            "selected": selected,
            "retrieved_lanes": lanes,
            "distinct_selected": torch.unique(selected.detach(), dim=1).size(1),
        }

    def eligible_ops(self) -> int:
        completed_slots = self.slot_count - 1
        return (
            g34.WORD_BITS * g36.KEY_BITS
            + 2 * g36.KEY_BITS * g36.KEY_BITS
            + g34.WORD_BITS * g36.VALUE_BITS
            + completed_slots * g36.KEY_BITS
            + READ_FEATURE_BITS * g34.STATE_BITS
            + HEADS * g36.KEY_BITS
        )


def build_cell(config: g34.CellConfig) -> RankSeparatedBinaryAttentionCell:
    if config.name == "direct_xnor" or config.family == "rank_binary_attention":
        return RankSeparatedBinaryAttentionCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "rank_binary_attention",
            rotation=3,
            second_round=False,
        ),
        g34.CellConfig(
            "rank_separated_binary_attention",
            "rank_binary_attention",
            rotation=3,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = 256
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_71_LOCAL_RANK_SEPARATED_BINARY_ATTENTION"
    g34.EXPERIMENT_QUESTION = (
        "Does preserving top-1/2/3 binary events in separate ranked lanes "
        "improve continuation meaning over three copies of top-1?"
    )
    g34.VERDICT_HEADER = "GLIM3 71 - RANK-SEPARATED BINARY ATTENTION VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_rank_lanes(device: torch.device) -> None:
    torch.manual_seed(71099)
    control = RankSeparatedBinaryAttentionCell(candidate_configs()[0]).to(device)
    candidate = RankSeparatedBinaryAttentionCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible operations")

    generator = torch.Generator(device=device).manual_seed(71100)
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
        raise AssertionError("rank lanes changed exact FIFO state")
    if not torch.equal(
        control_debug["selected"][:, 0],
        control_debug["selected"][:, 1],
    ):
        raise AssertionError("control did not repeat top-1")
    if not torch.all(candidate_debug["retrieved_lanes"].abs() == 1):
        raise AssertionError("ranked lanes escaped binary values")
    if not torch.all(control_read.abs() == 1) or not torch.all(
        candidate_read.abs() == 1
    ):
        raise AssertionError("ranked read escaped binary values")
    print(
        "[VERIFY-71] matched params/state/ops, repeated-top1 control, and "
        "rank-separated top3 binary lanes PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=71000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_rank_lanes(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["rank_separated_attention"] = {
            "heads": HEADS,
            "control": "top1 repeated in every lane",
            "candidate": "top1/top2/top3 preserved in ordered lanes",
            "inference_softmax": False,
            "inference_value_blend": False,
            "extra_recurrent_state_bits": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
