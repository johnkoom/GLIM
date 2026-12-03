#!/usr/bin/env python3
"""GLIM3_42: 64 fast form bits plus the proven 128 slow relation bits.

GLIM3_40 showed that 128 selectively retained bits solve the delayed-cue task
but freeze natural language. GLIM3_41 reduced the slow bank to 64 bits and lost
the cue entirely. This capacity-bound follow-up preserves the exact 128-bit
slow transition and adds a small 64-bit full-rate form bank. Total recurrent
state is 192 bits (24 bytes per stream), with no decay or cache.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34
import GLIM3_40_LOCAL_RELATION_NOVELTY_RETENTION as g40


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_42_local_fast64_slow128_results.json"
CODE_VERSION = "GLIM3_42_LOCAL_FAST64_SLOW128_BINARY_RELATION_V1"
FAST_BITS = 64
SLOW_BITS = 128
TOTAL_BITS = FAST_BITS + SLOW_BITS


class Fast64Slow128Cell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.fast_current = g34.BinaryLinear(g34.WORD_BITS, FAST_BITS)
        self.fast_memory = g34.BinaryLinear(FAST_BITS, FAST_BITS)
        self.fast_delta = g34.BinaryLinear(g34.WORD_BITS, FAST_BITS)
        self.fast_direction = g34.BinaryLinear(g34.WORD_BITS, FAST_BITS)
        self.slow_current = g34.BinaryLinear(g34.WORD_BITS, SLOW_BITS)
        self.slow_memory = g34.BinaryLinear(SLOW_BITS, SLOW_BITS)
        self.slow_delta = g34.BinaryLinear(g34.WORD_BITS, SLOW_BITS)
        self.slow_direction = g34.BinaryLinear(g34.WORD_BITS, SLOW_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, TOTAL_BITS, device=device)

    @staticmethod
    def proposal(
        word: torch.Tensor,
        memory: torch.Tensor,
        memory_word: torch.Tensor,
        current_layer: g34.BinaryLinear,
        memory_layer: g34.BinaryLinear,
        delta_layer: g34.BinaryLinear,
        direction_layer: g34.BinaryLinear,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        relation = g34.binary_product(word, memory_word)
        direction = torch.where(relation < 0, word, memory_word)
        value = g34.hard_sign(
            (
                current_layer(word)
                + memory_layer(memory)
                + delta_layer(relation)
                + direction_layer(direction)
            )
            / math.sqrt(4.0)
        )
        return value, relation

    def forward(
        self,
        word: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        fast, slow = state.split((FAST_BITS, SLOW_BITS), dim=-1)
        fast_next, fast_relation = self.proposal(
            word,
            fast,
            fast,
            self.fast_current,
            self.fast_memory,
            self.fast_delta,
            self.fast_direction,
        )
        slow_proposal, slow_relation = self.proposal(
            word,
            slow,
            slow[:, : g34.WORD_BITS],
            self.slow_current,
            self.slow_memory,
            self.slow_delta,
            self.slow_direction,
        )
        expanded_relation = torch.cat(
            (slow_relation, torch.roll(slow_relation, shifts=7, dims=-1)), dim=-1
        )
        if self.config.second_round:
            slow_write = (1.0 - expanded_relation) * 0.5
            slow_next = g34.hard_sign(
                slow_write * slow_proposal + (1.0 - slow_write) * slow
            )
        else:
            slow_write = torch.ones_like(slow)
            slow_next = slow_proposal
        next_state = torch.cat((fast_next, slow_next), dim=-1)
        return next_state, next_state, {
            "relation": torch.cat((fast_relation, expanded_relation), dim=-1),
            "error": slow_relation,
            "write": torch.cat((torch.ones_like(fast_next), slow_write), dim=-1),
            "slow_write": slow_write,
        }

    def eligible_ops(self) -> int:
        fast_ops = 3 * g34.WORD_BITS * FAST_BITS + FAST_BITS * FAST_BITS
        slow_ops = 3 * g34.WORD_BITS * SLOW_BITS + SLOW_BITS * SLOW_BITS
        return fast_ops + slow_ops


def build_cell(config: g34.CellConfig) -> nn.Module:
    if config.name == "direct_xnor" or config.family == "fast64_slow128":
        return Fast64Slow128Cell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor", "fast64_slow128", rotation=1, second_round=False
        ),
        g34.CellConfig(
            "fast64_slow128", "fast64_slow128", rotation=1, second_round=True
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = TOTAL_BITS
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_42_LOCAL_FAST64_SLOW128_BINARY_RELATION"
    g34.EXPERIMENT_QUESTION = (
        "Can the proven 128-bit delayed-context register coexist with a 64-bit "
        "full-rate form register without freezing natural language?"
    )
    g34.VERDICT_HEADER = "GLIM3 42 - FAST64/SLOW128 BINARY RELATION VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs
    g40.candidate_configs = candidate_configs


def verify_transition(device: torch.device) -> None:
    torch.manual_seed(42099)
    control = Fast64Slow128Cell(candidate_configs()[0]).to(device)
    candidate = Fast64Slow128Cell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    word = torch.randint(0, 2, (8, g34.WORD_BITS), device=device).mul(2).sub(1).float()
    state = torch.randint(0, 2, (8, TOTAL_BITS), device=device).mul(2).sub(1).float()
    control_next, _, _ = control(word, state)
    candidate_next, _, debug = candidate(word, state)
    if not torch.equal(candidate_next[:, :FAST_BITS], control_next[:, :FAST_BITS]):
        raise AssertionError("fast bank differs across matched arms")
    write = debug["slow_write"]
    old_slow = state[:, FAST_BITS:]
    candidate_slow = candidate_next[:, FAST_BITS:]
    control_slow = control_next[:, FAST_BITS:]
    if not torch.equal(candidate_slow[write == 0], old_slow[write == 0]):
        raise AssertionError("unselected slow bits were not retained")
    if not torch.equal(candidate_slow[write == 1], control_slow[write == 1]):
        raise AssertionError("selected slow bits differ from matched proposal")
    print(
        "[VERIFY-42] fast-match=PASS slow128-retain=PASS "
        f"slow-write={float(write.mean().item()):.3f} state={TOTAL_BITS} bits"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=42000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    g34.verify_model(device)
    verify_transition(device)
    if args.self_test:
        return

    synthetic = g40.synthetic_delayed_choice(args.cache, args.seed + 5000, device)
    if not synthetic["passed"]:
        payload = {
            "code_version": CODE_VERSION,
            "experiment": g34.EXPERIMENT_NAME,
            "question": g34.EXPERIMENT_QUESTION,
            "synthetic_delayed_choice": synthetic,
            "verdict": "SYNTHETIC_LONG_RANGE_REJECT",
            "natural_corpus_run": False,
            "packed_execution": {"actual_packed_xnor": 0},
        }
        g34.atomic_json(args.results, payload)
        print("[VERDICT] SYNTHETIC_LONG_RANGE_REJECT; natural corpus skipped")
        return

    payload = g34.run(args, device)
    payload["synthetic_delayed_choice"] = synthetic
    payload["transition"] = {
        "fast_bits": FAST_BITS,
        "slow_bits": SLOW_BITS,
        "total_state_bits": TOTAL_BITS,
        "state_bytes_per_stream": TOTAL_BITS // 8,
        "fast_rule": "full binary proposal every token",
        "slow_rule": "write on GLIM/state mismatch and otherwise retain",
        "decay": False,
        "candidate_extra_parameters": 0,
        "candidate_extra_xnor": 0,
        "candidate_extra_bit_selects_per_token": SLOW_BITS,
    }
    g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
