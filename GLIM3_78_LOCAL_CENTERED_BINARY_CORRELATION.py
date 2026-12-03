#!/usr/bin/env python3
"""GLIM3_78: centered bipolar correlation retrieval.

GLIM3_77 accumulated only positive XNOR evidence and collapsed into a majority
basin. This paired test keeps the same factorized memory and integer vote. The
control clips negative relation scores to zero; the candidate preserves signed
scores so dissimilar events subtract their values. Both reads are commutative,
integer-only at inference, and matched in state, parameters, and XNOR work.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34
import GLIM3_73_LOCAL_FACTORIZED_BINARY_KEY_VALUE as g73


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_78_local_centered_binary_correlation_results.json"
CODE_VERSION = "GLIM3_78_LOCAL_CENTERED_BINARY_CORRELATION_V1"


class CenteredBinaryCorrelationCell(g73.FactorizedBinaryKeyValueCell):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__(config)
        self._last_negative_fraction = torch.tensor(0.0)
        self._last_zero_fraction = torch.tensor(0.0)

    def _factorized_heads(
        self,
        matches: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, slots, _ = matches.shape
        local_scores = matches.view(
            batch, slots, g73.HEADS, g73.HEAD_BITS
        ).sum(dim=-1).transpose(1, 2)
        weights = (
            local_scores
            if self.config.error_read
            else local_scores.clamp_min(0.0)
        )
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
        self._last_negative_fraction = weights.lt(0).float().mean()
        self._last_zero_fraction = evidence.eq(0).float().mean()
        return retrieved.reshape(batch, g73.VALUE_BITS), local_scores.argmax(dim=-1)

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        next_state, read, debug = super().forward(word, state)
        debug["negative_relation_fraction"] = self._last_negative_fraction.to(
            word.device
        )
        debug["zero_evidence_fraction"] = self._last_zero_fraction.to(word.device)
        return next_state, read, debug


def build_cell(config: g34.CellConfig) -> CenteredBinaryCorrelationCell:
    if config.name == "direct_xnor" or config.family == "centered_correlation":
        return CenteredBinaryCorrelationCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "centered_correlation",
            rotation=5,
            second_round=True,
            error_read=False,
        ),
        g34.CellConfig(
            "centered_binary_correlation",
            "centered_correlation",
            rotation=5,
            second_round=True,
            error_read=True,
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = g73.STATE_BITS
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_78_LOCAL_CENTERED_BINARY_CORRELATION"
    g34.EXPERIMENT_QUESTION = (
        "Does signed bipolar relation evidence remove the majority basin of "
        "positive-only integer binary attention?"
    )
    g34.VERDICT_HEADER = "GLIM3 78 - CENTERED BINARY CORRELATION VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_centered_correlation(device: torch.device) -> None:
    torch.manual_seed(78099)
    control = CenteredBinaryCorrelationCell(candidate_configs()[0]).to(device)
    candidate = CenteredBinaryCorrelationCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("matched arms differ in parameter count")
    if control.eligible_ops() != candidate.eligible_ops():
        raise AssertionError("matched arms differ in eligible XNOR work")

    generator = torch.Generator(device=device).manual_seed(78100)
    batch = 32
    slots = candidate.slot_count - 1
    matches = torch.randint(
        0, 2, (batch, slots, g73.KEY_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    values = torch.randint(
        0, 2, (batch, slots, g73.VALUE_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    control_read, _ = control._factorized_heads(matches, values)
    candidate_read, _ = candidate._factorized_heads(matches, values)
    permutation = torch.randperm(slots, generator=generator, device=device)
    control_permuted, _ = control._factorized_heads(
        matches[:, permutation], values[:, permutation]
    )
    candidate_permuted, _ = candidate._factorized_heads(
        matches[:, permutation], values[:, permutation]
    )
    if not torch.equal(control_read, control_permuted) or not torch.equal(
        candidate_read, candidate_permuted
    ):
        raise AssertionError("correlation retrieval depends on FIFO slot order")
    if torch.equal(control_read, candidate_read):
        raise AssertionError("signed evidence never changed a synthetic read")
    if not torch.all(candidate_read.abs() == 1):
        raise AssertionError("centered correlation escaped binary values")
    if float(candidate._last_negative_fraction) <= 0.0:
        raise AssertionError("candidate did not retain negative evidence")
    if float(control._last_negative_fraction) != 0.0:
        raise AssertionError("positive-only control retained negative evidence")

    state = candidate.initial(batch, device)
    word = torch.randint(
        0, 2, (batch, g34.WORD_BITS), generator=generator, device=device
    ).mul(2).sub(1).float()
    control_state, control_output, _ = control(word, state)
    candidate_state, candidate_output, _ = candidate(word, state)
    if not torch.equal(control_state, candidate_state):
        raise AssertionError("correlation read changed exact FIFO state")
    if not torch.all(control_output.abs() == 1) or not torch.all(
        candidate_output.abs() == 1
    ):
        raise AssertionError("correlation output escaped binary values")
    print(
        "[VERIFY-78] matched state/params/XNOR work, permutation-invariant reads, "
        "and active signed bipolar subtraction PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=78000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    verify_centered_correlation(device)
    if not args.self_test:
        payload = g34.run(args, device)
        payload["centered_binary_correlation"] = {
            "heads": g73.HEADS,
            "head_bits": g73.HEAD_BITS,
            "control_weight": "max(0, bipolar XNOR sum)",
            "candidate_weight": "signed bipolar XNOR sum",
            "inference_softmax": False,
            "additional_state_bits": 0,
            "additional_parameters": 0,
            "additional_xnor": 0,
            "actual_packed_xnor": 0,
        }
        g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
