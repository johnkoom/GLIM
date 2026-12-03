#!/usr/bin/env python3
"""GLIM3_77: integer-weighted binary attention without softmax.

Hard event selection was unstable in GLIM3_70-74. This experiment keeps the
factorized 3x8-bit key/value memory but replaces per-head top1 retrieval with a
commutative integer vote. Positive XNOR/popcount evidence conditionally adds or
subtracts each binary value bit; a final threshold emits the retrieved bits.
The control is matched factorized hard top1. No float distance or softmax is
used by candidate inference.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34
import GLIM3_73_LOCAL_FACTORIZED_BINARY_KEY_VALUE as g73


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_77_local_integer_weighted_binary_attention_results.json"
CODE_VERSION = "GLIM3_77_LOCAL_INTEGER_WEIGHTED_BINARY_ATTENTION_V1"


class IntegerWeightedBinaryAttentionCell(g73.FactorizedBinaryKeyValueCell):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__(config)
        self._last_active_fraction = torch.tensor(0.0)
        self._last_weight_mean = torch.tensor(0.0)

    def _factorized_heads(
        self,
        matches: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.config.error_read:
            return super()._factorized_heads(matches, values)

        batch, slots, _ = matches.shape
        local_scores = matches.view(
            batch, slots, g73.HEADS, g73.HEAD_BITS
        ).sum(dim=-1).transpose(1, 2)
        # Scores are exact even integers in [-8, 8]. Only better-than-chance
        # relations vote; multiplying by a bipolar bit is conditional add/sub.
        weights = local_scores.clamp_min(0.0)
        value_heads = values.view(
            batch, slots, g73.HEADS, g73.HEAD_BITS
        ).permute(0, 2, 1, 3)
        evidence = (weights[:, :, :, None] * value_heads).sum(dim=2)
        fallback = g34.hard_sign(value_heads.sum(dim=2))
        hard = torch.where(
            evidence > 0,
            torch.ones_like(evidence),
            torch.where(evidence < 0, -torch.ones_like(evidence), fallback),
        )
        scale = float(max(slots * g73.HEAD_BITS, 1))
        surrogate = (evidence / scale).clamp(-1.0, 1.0)
        retrieved = hard + (surrogate - surrogate.detach())
        selected = local_scores.argmax(dim=-1)
        self._last_active_fraction = weights.gt(0).float().mean()
        self._last_weight_mean = weights.mean()
        return retrieved.reshape(batch, g73.VALUE_BITS), selected

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        next_state, read, debug = super().forward(word, state)
        debug["attention_active_fraction"] = self._last_active_fraction.to(
            word.device
        )
        debug["attention_integer_weight_mean"] = self._last_weight_mean.to(
            word.device
        )
        return next_state, read, debug


def build_cell(config: g34.CellConfig) -> IntegerWeightedBinaryAttentionCell:
    if config.name == "direct_xnor" or config.family == "integer_binary_attention":
        return IntegerWeightedBinaryAttentionCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "integer_binary_attention",
            rotation=5,
            second_round=True,
            error_read=False,
        ),
        g34.CellConfig(
            "integer_weighted_binary_attention",
            "integer_binary_attention",
            rotation=5,
            second_round=True,
            error_read=True,
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = g73.STATE_BITS
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_77_LOCAL_INTEGER_WEIGHTED_BINARY_ATTENTION"
    g34.EXPERIMENT_QUESTION = (
        "Does positive integer XNOR evidence compose several binary values more "
        "reliably than matched hard top1 factorized retrieval?"
    )
    g34.VERDICT_HEADER = "GLIM3 77 - INTEGER WEIGHTED BINARY ATTENTION VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_integer_attention(device: torch.device) -> None:
    torch.manual_seed(77099)
    control = IntegerWeightedBinaryAttentionCell(candidate_configs()[0]).to(device)
    candidate = IntegerWeightedBinaryAttentionCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible XNOR work")

    generator = torch.Generator(device=device).manual_seed(77100)
    batch = 32
    slots = candidate.slot_count - 1
    matches = torch.randint(
        0, 2, (batch, slots, g73.KEY_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    values = torch.randint(
        0, 2, (batch, slots, g73.VALUE_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    retrieved, _ = candidate._factorized_heads(matches, values)
    permutation = torch.randperm(slots, generator=generator, device=device)
    permuted, _ = candidate._factorized_heads(
        matches[:, permutation], values[:, permutation]
    )
    if not torch.equal(retrieved, permuted):
        raise AssertionError("integer weighted retrieval depends on FIFO slot order")
    if not torch.all(retrieved.abs() == 1):
        raise AssertionError("integer weighted retrieval escaped binary values")

    state = candidate.initial(batch, device)
    word = torch.randint(
        0, 2, (batch, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    control_state, control_read, _ = control(word, state)
    candidate_state, candidate_read, debug = candidate(word, state)
    if not torch.equal(control_state, candidate_state):
        raise AssertionError("attention read changed exact FIFO state")
    if not torch.all(control_read.abs() == 1) or not torch.all(
        candidate_read.abs() == 1
    ):
        raise AssertionError("attention read escaped binary values")
    active = float(debug["attention_active_fraction"])
    if not 0.0 < active < 1.0:
        raise AssertionError("positive relation gate is inactive or saturated")
    print(
        "[VERIFY-77] matched state/params/XNOR work, commutative integer vote, "
        "positive relation gate, and exact binary read PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=77000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_integer_attention(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["integer_weighted_binary_attention"] = {
            "heads": g73.HEADS,
            "head_bits": g73.HEAD_BITS,
            "inference_softmax": False,
            "weight": "max(0, bipolar XNOR sum)",
            "value_composition": "integer conditional add/subtract then sign",
            "additional_integer_vote_ops": (
                (g73.STATE_BITS // g73.SLOT_BITS - 1)
                * g73.VALUE_BITS
            ),
            "additional_state_bits": 0,
            "additional_parameters": 0,
            "additional_xnor": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
