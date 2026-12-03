#!/usr/bin/env python3
"""GLIM3_70: top-3 majority binary attention over exact event slots.

Question:
    Does bitwise consensus across the three closest binary context events form
    a more stable usage-meaning read than hard top-1 retrieval?
Invariant:
    Eight exact FIFO key/value slots, learned binary key/value projections,
    recurrent state, parameters, XNOR/popcount similarity work, output, data,
    seeds, and training schedule stay matched.
Branch:
    Control reads the highest-scoring value. Candidate reads a bitwise majority
    of the top three values. A soft selector is a backward surrogate only; the
    inference result is hard binary in both arms.
Gate:
    Use the shared foundry's semantic, pair, BPC, repetition, fresh-seed, and
    real-GLIM-versus-permuted-code gates without tuning.
Claim boundary:
    No inference softmax or weighted value blend is used. PyTorch simulates the
    binary path; actually executed packed XNOR remains zero.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34
import GLIM3_36_LOCAL_BINARY_CONTENT_ADDRESS_FOUNDRY as g36


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_70_local_top3_binary_attention_results.json"
CODE_VERSION = "GLIM3_70_LOCAL_TOP3_BINARY_ATTENTION_V1"
TOP_K = 3


class TopKBinaryAttentionCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        if g34.STATE_BITS % g36.SLOT_BITS != 0:
            raise ValueError("state width must contain whole key/value slots")
        self.slot_count = g34.STATE_BITS // g36.SLOT_BITS
        if self.slot_count - 1 < TOP_K:
            raise ValueError("not enough completed slots for top-k majority")
        self.query_word = g34.BinaryLinear(g34.WORD_BITS, g36.KEY_BITS)
        self.query_previous = g34.BinaryLinear(g36.KEY_BITS, g36.KEY_BITS)
        self.query_bind = g34.BinaryLinear(g36.KEY_BITS, g36.KEY_BITS)
        self.value_word = g34.BinaryLinear(g34.WORD_BITS, g36.VALUE_BITS)
        self.read = g34.BinaryLinear(g36.READ_FEATURE_BITS, g34.STATE_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, g34.STATE_BITS, device=device)

    def _retrieve(
        self,
        scores: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k = TOP_K if self.config.second_round else 1
        indices = scores.topk(k, dim=-1).indices
        gather_index = indices[:, :, None].expand(-1, -1, g36.VALUE_BITS)
        selected = values.gather(1, gather_index)
        hard = g34.hard_sign(selected.sum(dim=1))

        # The forward value is exactly hard top-k consensus. This dense path
        # exists only to provide selector gradients during formula search.
        soft_selector = torch.softmax(scores / math.sqrt(g36.KEY_BITS), dim=-1)
        soft = (soft_selector[:, :, None] * values).sum(dim=1)
        retrieved = hard + (soft - soft.detach())
        return retrieved, indices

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
        retrieved, selected = self._retrieve(scores, values)
        relation = g34.binary_product(query, retrieved)
        read_features = torch.cat(
            (word, query, current_value, retrieved, relation), dim=-1
        )
        read = g34.hard_sign(self.read(read_features))
        next_state = new_slots.reshape(state.size(0), g34.STATE_BITS)
        return next_state, read, {
            "relation": relation,
            "error": key_bind,
            "scores": scores,
            "selected": selected,
            "retrieved": retrieved,
            "top_k": selected.size(1),
        }

    def eligible_ops(self) -> int:
        completed_slots = self.slot_count - 1
        return (
            g34.WORD_BITS * g36.KEY_BITS
            + 2 * g36.KEY_BITS * g36.KEY_BITS
            + g34.WORD_BITS * g36.VALUE_BITS
            + completed_slots * g36.KEY_BITS
            + g36.READ_FEATURE_BITS * g34.STATE_BITS
            + 2 * g36.KEY_BITS
        )


def build_cell(config: g34.CellConfig) -> TopKBinaryAttentionCell:
    if config.name == "direct_xnor" or config.family == "top3_binary_attention":
        return TopKBinaryAttentionCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "top3_binary_attention",
            rotation=3,
            second_round=False,
        ),
        g34.CellConfig(
            "top3_binary_attention",
            "top3_binary_attention",
            rotation=3,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = 256
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_70_LOCAL_TOP3_BINARY_ATTENTION"
    g34.EXPERIMENT_QUESTION = (
        "Does top-3 bitwise event consensus beat hard top-1 binary content "
        "addressing on natural continuation meaning?"
    )
    g34.VERDICT_HEADER = "GLIM3 70 - TOP3 BINARY ATTENTION VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_top3_attention(device: torch.device) -> None:
    torch.manual_seed(70099)
    control = TopKBinaryAttentionCell(candidate_configs()[0]).to(device)
    candidate = TopKBinaryAttentionCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in XNOR-eligible operations")

    generator = torch.Generator(device=device).manual_seed(70100)
    state = candidate.initial(32, device)
    word = None
    for _ in range(10):
        word = torch.randint(
            0, 2, (32, g34.WORD_BITS), generator=generator, device=device
        ).mul(2).sub(1).float()
        state, _, _ = candidate(word, state)
    if word is None:
        raise AssertionError("synthetic sequence was empty")
    control_state, _, control_debug = control(word, state)
    candidate_state, read, candidate_debug = candidate(word, state)
    if not torch.equal(control_state, candidate_state):
        raise AssertionError("read rule changed exact FIFO state")
    if control_debug["top_k"] != 1 or candidate_debug["top_k"] != TOP_K:
        raise AssertionError("registered top-k values changed")
    if not torch.all(candidate_debug["retrieved"].abs() == 1):
        raise AssertionError("top-k majority escaped binary values")
    if not torch.all(read.abs() == 1):
        raise AssertionError("top-k read escaped binary values")
    print(
        "[VERIFY-70] matched params/state/XNOR work, hard top1 control, and "
        "hard top3 binary-majority candidate PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=70000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_top3_attention(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["binary_attention"] = {
            "control": "hard top1 value",
            "candidate": "hard top3 bitwise-majority value",
            "slots": g34.STATE_BITS // g36.SLOT_BITS,
            "key_bits": g36.KEY_BITS,
            "value_bits": g36.VALUE_BITS,
            "inference_softmax": False,
            "inference_weighted_value_blend": False,
            "candidate_extra_boolean_vote_ops": 2 * g36.VALUE_BITS,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
