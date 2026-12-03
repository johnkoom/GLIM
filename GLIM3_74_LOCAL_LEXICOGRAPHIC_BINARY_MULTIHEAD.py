#!/usr/bin/env python3
"""GLIM3_74: lexicographic hard binary multi-head retrieval.

GLIM3_73 split keys and values into three 8-bit heads, but an 8-bit match often
ties. Plain argmax then selects the earliest FIFO slot, making semantic recall
depend on storage position. This experiment preserves each head's local match
as the primary criterion and uses the already-computed full 24-bit match only
to break local ties. No state, parameter, or XNOR work is added.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34
import GLIM3_73_LOCAL_FACTORIZED_BINARY_KEY_VALUE as g73


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_74_local_lexicographic_binary_multihead_results.json"
CODE_VERSION = "GLIM3_74_LOCAL_LEXICOGRAPHIC_BINARY_MULTIHEAD_V1"
LEXICOGRAPHIC_BASE = 2 * g73.KEY_BITS + 1


class LexicographicBinaryMultiheadCell(g73.FactorizedBinaryKeyValueCell):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__(config)
        self._last_tie_rate = torch.tensor(0.0)
        self._last_secondary_switch = torch.tensor(0.0)

    def _factorized_heads(
        self,
        matches: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, slots, _ = matches.shape
        local_scores = matches.view(
            batch, slots, g73.HEADS, g73.HEAD_BITS
        ).sum(dim=-1).transpose(1, 2)
        local_max = local_scores.max(dim=-1, keepdim=True).values
        ties = local_scores.eq(local_max)
        self._last_tie_rate = ties.sum(dim=-1).gt(1).float().mean()

        local_selected = local_scores.argmax(dim=-1)
        if self.config.error_read:
            full_scores = matches.sum(dim=-1)
            lexicographic = (
                local_scores * LEXICOGRAPHIC_BASE + full_scores[:, None, :]
            )
            selected = lexicographic.argmax(dim=-1)
        else:
            selected = local_selected
        self._last_secondary_switch = (
            selected != local_selected
        ).float().mean()

        value_heads = values.view(
            batch, slots, g73.HEADS, g73.HEAD_BITS
        ).permute(0, 2, 1, 3)
        hard = value_heads.gather(
            2,
            selected[:, :, None, None].expand(
                -1, -1, 1, g73.HEAD_BITS
            ),
        ).squeeze(2)

        # Both arms use the same local-score surrogate. The candidate changes
        # only the exact forward decision among locally tied events.
        soft_selector = torch.softmax(
            local_scores / math.sqrt(g73.HEAD_BITS), dim=-1
        )
        soft = (soft_selector[:, :, :, None] * value_heads).sum(dim=2)
        retrieved = self._ste_value(hard, soft)
        return retrieved.reshape(batch, g73.VALUE_BITS), selected

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        next_state, read, debug = super().forward(word, state)
        debug["local_tie_rate"] = self._last_tie_rate.to(word.device)
        debug["secondary_switch_rate"] = self._last_secondary_switch.to(
            word.device
        )
        return next_state, read, debug


def build_cell(config: g34.CellConfig) -> LexicographicBinaryMultiheadCell:
    if config.name == "direct_xnor" or config.family == "lexicographic_multihead":
        return LexicographicBinaryMultiheadCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "lexicographic_multihead",
            rotation=5,
            second_round=True,
            error_read=False,
        ),
        g34.CellConfig(
            "lexicographic_binary_multihead",
            "lexicographic_multihead",
            rotation=5,
            second_round=True,
            error_read=True,
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = g73.STATE_BITS
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_74_LOCAL_LEXICOGRAPHIC_BINARY_MULTIHEAD"
    g34.EXPERIMENT_QUESTION = (
        "Does full-key integer tie-breaking stabilize factorized 3x8-bit "
        "binary key/value retrieval without extra state, parameters, or XNOR?"
    )
    g34.VERDICT_HEADER = "GLIM3 74 - LEXICOGRAPHIC BINARY MULTIHEAD VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_lexicographic_retrieval(device: torch.device) -> None:
    torch.manual_seed(74099)
    control = LexicographicBinaryMultiheadCell(candidate_configs()[0]).to(device)
    candidate = LexicographicBinaryMultiheadCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("tie breaker changed eligible XNOR work")

    generator = torch.Generator(device=device).manual_seed(74100)
    state = candidate.initial(64, device)
    switch_seen = False
    for _ in range(20):
        word = torch.randint(
            0, 2, (64, g34.WORD_BITS), generator=generator, device=device
        ).mul(2).sub(1).float()
        state, _, _ = candidate(word, state)
        control_state, control_read, control_debug = control(word, state)
        candidate_state, candidate_read, candidate_debug = candidate(word, state)
        if not torch.equal(control_state, candidate_state):
            raise AssertionError("tie breaker changed exact FIFO state")
        if float(candidate_debug["secondary_switch_rate"]) > 0.0:
            switch_seen = True
        if not torch.all(candidate_debug["retrieved_value"].abs() == 1):
            raise AssertionError("lexicographic retrieval escaped binary values")
        if not torch.all(control_read.abs() == 1) or not torch.all(
            candidate_read.abs() == 1
        ):
            raise AssertionError("lexicographic read escaped binary values")
        state = candidate_state
    if not switch_seen:
        raise AssertionError("synthetic run never exercised a local tie break")
    if float(candidate_debug["local_tie_rate"]) <= 0.0:
        raise AssertionError("synthetic run did not expose local score ties")
    print(
        "[VERIFY-74] matched state/params/XNOR work, local-first selection, "
        "and exercised full-key integer tie breaking PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=74000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_lexicographic_retrieval(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["lexicographic_binary_multihead"] = {
            "heads": g73.HEADS,
            "head_key_value_bits": g73.HEAD_BITS,
            "primary": "local_8bit_xnor_popcount",
            "secondary": "full_24bit_xnor_popcount_on_local_ties",
            "additional_state_bits": 0,
            "additional_parameters": 0,
            "additional_xnor": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
