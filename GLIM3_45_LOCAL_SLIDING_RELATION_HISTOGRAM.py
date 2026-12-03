#!/usr/bin/env python3
"""GLIM3_45: exact 16-step binary relation histogram.

GLIM3_44 accumulated relation evidence until saturation. This single-variable
successor stores the last 16 evidence words in a binary ring and updates counts
with an exact integer rule:

    count[t] = count[t-1] + evidence[t] - evidence[t-16]

The control keeps the same ring, parameters, and state allocation but omits the
subtraction. The candidate therefore represents a bounded distribution rather
than an irreversible basin. There is no temporal decay or float state.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34
import GLIM3_44_LOCAL_BINARY_RELATION_COUNTER as g44


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_45_local_sliding_relation_histogram_results.json"
CODE_VERSION = "GLIM3_45_LOCAL_SLIDING_RELATION_HISTOGRAM_V1"

WINDOW = 16
RING_BITS = WINDOW * g44.COUNTER_LANES
SIMULATOR_LANES = g44.FAST_BITS + g44.COUNTER_LANES + RING_BITS
COUNT_STORAGE_BITS = 6
LOGICAL_STATE_BITS = (
    g44.FAST_BITS
    + COUNT_STORAGE_BITS * g44.COUNTER_LANES
    + RING_BITS
    + WINDOW
)
READ_BITS = g44.READ_BITS

OLD_DISTRIBUTION = 16
RECENT_DISTRIBUTION = 12
SYNTHETIC_PREFIX = OLD_DISTRIBUTION + RECENT_DISTRIBUTION
SYNTHETIC_STEPS = 100

BASE_MODEL = g34.TinyGLIMMeaningLM


def window_integer_ste(value: torch.Tensor) -> torch.Tensor:
    clipped = value.clamp(-WINDOW, WINDOW)
    rounded = clipped.round()
    return clipped + (rounded - clipped).detach()


def window_threshold(value: torch.Tensor, threshold: int) -> torch.Tensor:
    hard = torch.where(
        value.abs() >= threshold,
        torch.ones_like(value),
        -torch.ones_like(value),
    )
    surrogate = (value.abs() / float(threshold)).clamp(0.0, 1.0) * 2.0 - 1.0
    return surrogate + (hard - surrogate).detach()


class SlidingRelationCell(g44.RelationCounterCell):
    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        fast = torch.ones(batch, g44.FAST_BITS, device=device)
        counts = torch.zeros(batch, g44.COUNTER_LANES, device=device)
        ring = torch.zeros(batch, RING_BITS, device=device)
        return torch.cat((fast, counts, ring), dim=-1)

    @staticmethod
    def binary_read(fast: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (
                fast,
                g34.hard_sign(counts),
                window_threshold(counts, 4),
                window_threshold(counts, 8),
            ),
            dim=-1,
        )

    def forward(self, word: torch.Tensor, state: torch.Tensor):
        fast, counts, flat_ring = state.split(
            (g44.FAST_BITS, g44.COUNTER_LANES, RING_BITS), dim=-1
        )
        ring = flat_ring.reshape(-1, WINDOW, g44.COUNTER_LANES)
        relation = g34.binary_product(word, fast[:, : g34.WORD_BITS])
        direction = torch.where(relation < 0, word, fast[:, : g34.WORD_BITS])
        fast_next = g34.hard_sign(
            (
                self.fast_current(word)
                + self.fast_memory(fast)
                + self.fast_delta(relation)
                + self.fast_direction(direction)
            )
            / math.sqrt(4.0)
        )
        evidence = g34.hard_sign(
            (
                self.count_word(word)
                + self.count_relation(relation)
                + self.count_memory(g34.hard_sign(counts))
            )
            / math.sqrt(3.0)
        )
        outgoing = ring[:, -1]
        next_ring = torch.cat((evidence[:, None], ring[:, :-1]), dim=1)
        if self.config.second_round:
            next_counts = window_integer_ste(counts + evidence - outgoing)
        else:
            next_counts = window_integer_ste(counts + evidence)
        next_state = torch.cat(
            (fast_next, next_counts, next_ring.reshape(-1, RING_BITS)), dim=-1
        )
        read = self.binary_read(fast_next, next_counts)
        return next_state, read, {
            "relation": relation,
            "error": evidence,
            "outgoing": outgoing,
            "counter_mean_abs": next_counts.abs().mean(),
            "counter_saturation": (next_counts.abs() >= WINDOW).float().mean(),
        }


class SlidingMeaningLM(BASE_MODEL):
    def __init__(self, frame_table: torch.Tensor, config: g34.CellConfig) -> None:
        super().__init__(frame_table, config)
        self.output = g34.BinaryLinear(READ_BITS, g34.FRAME_BITS)

    def eligible_xnor_ops(self) -> int:
        return (
            int(self.cell.eligible_ops())
            + READ_BITS * g34.FRAME_BITS
            + self.frame_table.size(0) * g34.FRAME_BITS
        )


def build_cell(config: g34.CellConfig) -> SlidingRelationCell:
    if config.name == "direct_xnor" or config.family == "sliding_relation":
        return SlidingRelationCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor", "sliding_relation", rotation=1, second_round=False
        ),
        g34.CellConfig(
            "sliding_relation_h16", "sliding_relation", rotation=1, second_round=True
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = SIMULATOR_LANES
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_45_LOCAL_SLIDING_RELATION_HISTOGRAM"
    g34.EXPERIMENT_QUESTION = (
        "Does exact add-current/subtract-expired binary relation counting preserve "
        "usage distribution without the saturation attractor of cumulative counts?"
    )
    g34.VERDICT_HEADER = "GLIM3 45 - SLIDING RELATION HISTOGRAM VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs
    g34.TinyGLIMMeaningLM = SlidingMeaningLM

    g44.CounterMeaningLM = SlidingMeaningLM
    g44.candidate_configs = candidate_configs
    g44.COUNTER_LIMIT = WINDOW
    g44.PREFIX_LENGTH = SYNTHETIC_PREFIX
    g44.SYNTHETIC_STEPS = SYNTHETIC_STEPS
    g44.distribution_batch = sliding_distribution_batch


def sliding_distribution_batch(
    batch: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mode = torch.randint(0, 2, (batch,), generator=generator, device=device)

    old_draws = torch.rand(
        (batch, OLD_DISTRIBUTION), generator=generator, device=device
    )
    old_probability_two = torch.where(
        mode[:, None] == 0,
        torch.full_like(old_draws, 0.20),
        torch.full_like(old_draws, 0.80),
    )
    old = torch.where(
        old_draws < old_probability_two,
        torch.full_like(old_draws, 2, dtype=torch.long),
        torch.full_like(old_draws, 3, dtype=torch.long),
    )

    recent_draws = torch.rand(
        (batch, RECENT_DISTRIBUTION), generator=generator, device=device
    )
    recent_probability_two = torch.where(
        mode[:, None] == 0,
        torch.full_like(recent_draws, 0.80),
        torch.full_like(recent_draws, 0.20),
    )
    recent = torch.where(
        recent_draws < recent_probability_two,
        torch.full_like(recent_draws, 2, dtype=torch.long),
        torch.full_like(recent_draws, 3, dtype=torch.long),
    )
    suffix = torch.tensor(g44.SUFFIX_IDS, device=device, dtype=torch.long)[None].expand(batch, -1)
    target = mode + 8
    delimiter = torch.full((batch, 1), 10, device=device, dtype=torch.long)
    sequence = torch.cat((old, recent, suffix, target[:, None], delimiter), dim=1)
    return sequence[:, :-1], sequence[:, 1:], target


def verify_window(device: torch.device) -> None:
    torch.manual_seed(45099)
    candidate = SlidingRelationCell(candidate_configs()[1]).to(device)
    state = candidate.initial(4, device)
    generator = torch.Generator(device=device).manual_seed(45100)
    read = None
    for _ in range(WINDOW + 5):
        word = torch.randint(
            0, 2, (4, g34.WORD_BITS), generator=generator, device=device
        ).mul(2).sub(1).float()
        state, read, _ = candidate(word, state)
        counts = state[:, g44.FAST_BITS : g44.FAST_BITS + g44.COUNTER_LANES]
        ring = state[:, -RING_BITS:].reshape(-1, WINDOW, g44.COUNTER_LANES)
        if not torch.equal(counts, ring.sum(dim=1)):
            raise AssertionError("sliding counts differ from exact ring sum")
    if counts.abs().max().item() > WINDOW or not torch.equal(counts, counts.round()):
        raise AssertionError("sliding count escaped exact integer bounds")
    if read is None or not torch.all(read.abs() == 1):
        raise AssertionError("sliding histogram read escaped binary planes")
    print(
        "[VERIFY-45] count=sum(last16 evidence) PASS "
        f"logical-state={LOGICAL_STATE_BITS} bits ({LOGICAL_STATE_BITS / 8:.0f} bytes)"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=45000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    g34.verify_model(device)
    verify_window(device)
    if args.self_test:
        return

    distribution = g44.distribution_arena(args.cache, args.seed + 5000, device)
    if not distribution["passed"]:
        payload = {
            "code_version": CODE_VERSION,
            "experiment": g34.EXPERIMENT_NAME,
            "question": g34.EXPERIMENT_QUESTION,
            "synthetic_distribution": distribution,
            "verdict": "SYNTHETIC_DISTRIBUTION_REJECT",
            "natural_corpus_run": False,
            "packed_execution": {"actual_packed_xnor": 0},
        }
        g34.atomic_json(args.results, payload)
        print("[VERDICT] SYNTHETIC_DISTRIBUTION_REJECT; natural corpus skipped")
        return

    payload = g34.run(args, device)
    payload["synthetic_distribution"] = distribution
    payload["sliding_state"] = {
        "window": WINDOW,
        "update": "count += current evidence - evidence leaving the ring",
        "fast_binary_bits": g44.FAST_BITS,
        "counter_lanes": g44.COUNTER_LANES,
        "counter_range": [-WINDOW, WINDOW],
        "ring_bits": RING_BITS,
        "logical_state_bits_per_stream": LOGICAL_STATE_BITS,
        "logical_state_bytes_per_stream": LOGICAL_STATE_BITS // 8,
        "read_bits": READ_BITS,
        "decay": False,
        "candidate_extra_parameters": 0,
        "candidate_extra_integer_add_sub_per_token": 2 * g44.COUNTER_LANES,
    }
    g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
