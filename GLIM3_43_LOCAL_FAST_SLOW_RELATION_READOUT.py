#!/usr/bin/env python3
"""GLIM3_43: fast form plus slow-context XNOR relation readout.

The 192-bit internal state from GLIM3_42 is retained, but the slow register is
never exposed directly to the output. Both arms read exactly 128 bits:

    fast form || XNOR(fast form, first 64 slow-context bits)

Thus the output receives local form and the binary relation by which persistent
context changes that form. The control and candidate share the same readout,
parameters, state size, and operation schedule; only the slow transition is
full overwrite versus relation-novelty retention.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34
import GLIM3_40_LOCAL_RELATION_NOVELTY_RETENTION as g40
import GLIM3_42_LOCAL_FAST64_SLOW128_BINARY_RELATION as g42


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_43_local_fast_slow_relation_readout_results.json"
CODE_VERSION = "GLIM3_43_LOCAL_FAST_SLOW_RELATION_READOUT_V1"
READ_BITS = 128

BASE_MODEL = g34.TinyGLIMMeaningLM


class RelationReadCell(g42.Fast64Slow128Cell):
    def forward(self, word: torch.Tensor, state: torch.Tensor):
        next_state, _, debug = super().forward(word, state)
        fast = next_state[:, : g42.FAST_BITS]
        slow = next_state[:, g42.FAST_BITS :]
        contextual_relation = g34.binary_product(
            fast, slow[:, : g42.FAST_BITS]
        )
        read = torch.cat((fast, contextual_relation), dim=-1)
        debug["contextual_relation"] = contextual_relation
        return next_state, read, debug

    def eligible_ops(self) -> int:
        return super().eligible_ops() + g42.FAST_BITS


class RelationReadMeaningLM(BASE_MODEL):
    def __init__(self, frame_table: torch.Tensor, config: g34.CellConfig) -> None:
        super().__init__(frame_table, config)
        self.output = g34.BinaryLinear(READ_BITS, g34.FRAME_BITS)

    def eligible_xnor_ops(self) -> int:
        return (
            int(self.cell.eligible_ops())
            + READ_BITS * g34.FRAME_BITS
            + self.frame_table.size(0) * g34.FRAME_BITS
        )


def build_cell(config: g34.CellConfig) -> RelationReadCell:
    if config.name == "direct_xnor" or config.family == "relation_read":
        return RelationReadCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor", "relation_read", rotation=1, second_round=False
        ),
        g34.CellConfig(
            "fast_slow_relation_read", "relation_read", rotation=1, second_round=True
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = g42.TOTAL_BITS
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_43_LOCAL_FAST_SLOW_RELATION_READOUT"
    g34.EXPERIMENT_QUESTION = (
        "Can persistent slow context improve meaning without causing an attractor "
        "when output sees it only through an XNOR relation with fast form?"
    )
    g34.VERDICT_HEADER = "GLIM3 43 - FAST/SLOW RELATION READOUT VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs
    g34.TinyGLIMMeaningLM = RelationReadMeaningLM
    g40.candidate_configs = candidate_configs


def verify_read_boundary(device: torch.device) -> None:
    torch.manual_seed(43099)
    control = RelationReadCell(candidate_configs()[0]).to(device)
    candidate = RelationReadCell(candidate_configs()[1]).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    word = torch.randint(0, 2, (8, g34.WORD_BITS), device=device).mul(2).sub(1).float()
    state = torch.randint(0, 2, (8, g42.TOTAL_BITS), device=device).mul(2).sub(1).float()
    control_state, control_read, _ = control(word, state)
    candidate_state, candidate_read, debug = candidate(word, state)
    if control_read.shape[-1] != READ_BITS or candidate_read.shape[-1] != READ_BITS:
        raise AssertionError("relation readout width changed")
    if not torch.equal(control_read[:, : g42.FAST_BITS], candidate_read[:, : g42.FAST_BITS]):
        raise AssertionError("matched fast read differs across arms")
    expected = g34.binary_product(
        candidate_state[:, : g42.FAST_BITS],
        candidate_state[:, g42.FAST_BITS : g42.FAST_BITS * 2],
    )
    if not torch.equal(candidate_read[:, g42.FAST_BITS :], expected):
        raise AssertionError("slow context escaped the registered XNOR relation")
    if not torch.all(candidate_read.abs() == 1):
        raise AssertionError("relation readout escaped binary values")
    print(
        "[VERIFY-43] read=fast64||XNOR(fast64,slow64) PASS "
        f"slow-write={float(debug['slow_write'].mean().item()):.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=43000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    g34.verify_model(device)
    verify_read_boundary(device)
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
        "internal_state_bits": g42.TOTAL_BITS,
        "state_bytes_per_stream": g42.TOTAL_BITS // 8,
        "read_bits": READ_BITS,
        "read_formula": "fast64 || XNOR(fast64, slow64)",
        "raw_slow_state_exposed_to_output": False,
        "decay": False,
        "candidate_extra_parameters": 0,
        "candidate_extra_xnor": 0,
        "candidate_extra_bit_selects_per_token": g42.SLOW_BITS,
    }
    g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
