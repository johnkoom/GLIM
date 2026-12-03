#!/usr/bin/env python3
"""GLIM3_41: fast form state plus slow relation-retained meaning state.

GLIM3_40 proved that relation-novelty retention solves a 15-step delayed cue
but freezes natural-language generation. This experiment keeps the same total
128 state bits and splits their responsibility:

* 64 fast bits overwrite every token for local form and syntax.
* 64 slow bits write only on GLIM/state mismatch for persistent context.

Both arms have identical parameters and XNOR-eligible operations. The control
fully overwrites both banks; the candidate changes only the slow-bank write
boundary. There is no decay, embedding, attention cache, or extra state.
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
DEFAULT_RESULTS = ROOT / "glim3_41_local_fast_slow_binary_relation_results.json"
CODE_VERSION = "GLIM3_41_LOCAL_FAST_SLOW_BINARY_RELATION_V1"
BANK_BITS = 64


class FastSlowRelationCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.fast_current = g34.BinaryLinear(g34.WORD_BITS, BANK_BITS)
        self.fast_memory = g34.BinaryLinear(BANK_BITS, BANK_BITS)
        self.fast_delta = g34.BinaryLinear(g34.WORD_BITS, BANK_BITS)
        self.fast_direction = g34.BinaryLinear(g34.WORD_BITS, BANK_BITS)
        self.slow_current = g34.BinaryLinear(g34.WORD_BITS, BANK_BITS)
        self.slow_memory = g34.BinaryLinear(BANK_BITS, BANK_BITS)
        self.slow_delta = g34.BinaryLinear(g34.WORD_BITS, BANK_BITS)
        self.slow_direction = g34.BinaryLinear(g34.WORD_BITS, BANK_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, 2 * BANK_BITS, device=device)

    @staticmethod
    def relation_proposal(
        word: torch.Tensor,
        memory: torch.Tensor,
        current_layer: g34.BinaryLinear,
        memory_layer: g34.BinaryLinear,
        delta_layer: g34.BinaryLinear,
        direction_layer: g34.BinaryLinear,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        relation = g34.binary_product(word, memory)
        direction = torch.where(relation < 0, word, memory)
        proposal = g34.hard_sign(
            (
                current_layer(word)
                + memory_layer(memory)
                + delta_layer(relation)
                + direction_layer(direction)
            )
            / math.sqrt(4.0)
        )
        return proposal, relation

    def forward(
        self,
        word: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        fast, slow = state.split(BANK_BITS, dim=-1)
        fast_next, fast_relation = self.relation_proposal(
            word,
            fast,
            self.fast_current,
            self.fast_memory,
            self.fast_delta,
            self.fast_direction,
        )
        slow_proposal, slow_relation = self.relation_proposal(
            word,
            slow,
            self.slow_current,
            self.slow_memory,
            self.slow_delta,
            self.slow_direction,
        )
        if self.config.second_round:
            slow_write = (1.0 - slow_relation) * 0.5
            slow_next = g34.hard_sign(
                slow_write * slow_proposal + (1.0 - slow_write) * slow
            )
        else:
            slow_write = torch.ones_like(slow)
            slow_next = slow_proposal
        next_state = torch.cat((fast_next, slow_next), dim=-1)
        return next_state, next_state, {
            "relation": torch.cat((fast_relation, slow_relation), dim=-1),
            "error": slow_relation,
            "write": torch.cat((torch.ones_like(fast_next), slow_write), dim=-1),
            "slow_write": slow_write,
        }

    def eligible_ops(self) -> int:
        per_bank = (
            3 * g34.WORD_BITS * BANK_BITS + BANK_BITS * BANK_BITS
        )
        return 2 * per_bank


def build_cell(config: g34.CellConfig) -> nn.Module:
    if config.name == "direct_xnor" or config.family == "fast_slow_relation":
        return FastSlowRelationCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "fast_slow_relation",
            rotation=1,
            second_round=False,
        ),
        g34.CellConfig(
            "fast_slow_relation",
            "fast_slow_relation",
            rotation=1,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = 128
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_41_LOCAL_FAST_SLOW_BINARY_RELATION"
    g34.EXPERIMENT_QUESTION = (
        "Can a full-rate 64-bit form bank prevent freezing while a matched "
        "64-bit relation-retained bank preserves delayed usage context?"
    )
    g34.VERDICT_HEADER = "GLIM3 41 - FAST/SLOW BINARY RELATION VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs
    g40.candidate_configs = candidate_configs


def verify_transition(device: torch.device) -> None:
    torch.manual_seed(41099)
    control = FastSlowRelationCell(candidate_configs()[0]).to(device)
    candidate = FastSlowRelationCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    word = torch.randint(0, 2, (8, g34.WORD_BITS), device=device).mul(2).sub(1).float()
    state = torch.randint(0, 2, (8, g34.STATE_BITS), device=device).mul(2).sub(1).float()
    control_next, _, _ = control(word, state)
    candidate_next, _, debug = candidate(word, state)
    if not torch.equal(candidate_next[:, :BANK_BITS], control_next[:, :BANK_BITS]):
        raise AssertionError("fast form bank differs across matched arms")
    slow_write = debug["slow_write"]
    old_slow = state[:, BANK_BITS:]
    if not torch.equal(candidate_next[:, BANK_BITS:][slow_write == 0], old_slow[slow_write == 0]):
        raise AssertionError("unselected slow bits were not retained")
    if not torch.equal(
        candidate_next[:, BANK_BITS:][slow_write == 1],
        control_next[:, BANK_BITS:][slow_write == 1],
    ):
        raise AssertionError("selected slow bits differ from matched proposal")
    print(
        "[VERIFY-41] fast-match=PASS slow-retain=PASS "
        f"slow-write={float(slow_write.mean().item()):.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=41000)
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
        "fast_bank_bits": BANK_BITS,
        "slow_bank_bits": BANK_BITS,
        "fast_rule": "full binary proposal every token",
        "slow_rule": "write on GLIM/state mismatch and otherwise retain",
        "decay": False,
        "candidate_extra_parameters": 0,
        "candidate_extra_xnor": 0,
        "candidate_extra_bit_selects_per_token": BANK_BITS,
    }
    g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
