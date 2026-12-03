#!/usr/bin/env python3
"""GLIM3_44: low-bit relation counts as distributional meaning.

One-bit retention solved isolated cues but collapsed natural language. This
candidate represents meaning as accumulated usage evidence instead: a fast
128-bit recurrent state tracks local form while 128 signed saturating counters
accumulate learned GLIM/state relation evidence in [-7, 7]. The persistent
counter state is exactly representable by four bitplanes per lane.

Output never consumes float counters. It reads only binary fast bits, counter
sign bits, and two magnitude threshold planes. The candidate adds integer
increment and saturation; no decay, embedding, softmax, or attention cache.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_44_local_binary_relation_counter_results.json"
CODE_VERSION = "GLIM3_44_LOCAL_BINARY_RELATION_COUNTER_V1"

FAST_BITS = 128
COUNTER_LANES = 128
COUNTER_LIMIT = 7
SIMULATOR_LANES = FAST_BITS + COUNTER_LANES
LOGICAL_STATE_BITS = FAST_BITS + 4 * COUNTER_LANES
READ_BITS = FAST_BITS + 3 * COUNTER_LANES

SYNTHETIC_STEPS = 120
PREFIX_LENGTH = 12
SUFFIX_IDS = (4, 5, 6, 7)
SYNTHETIC_ACCURACY_GATE = 0.75
SYNTHETIC_GAIN_GATE = 0.08

BASE_MODEL = g34.TinyGLIMMeaningLM


def integer_ste(value: torch.Tensor) -> torch.Tensor:
    clipped = value.clamp(-COUNTER_LIMIT, COUNTER_LIMIT)
    rounded = clipped.round()
    return clipped + (rounded - clipped).detach()


def threshold_plane(value: torch.Tensor, threshold: int) -> torch.Tensor:
    hard = torch.where(
        value.abs() >= threshold,
        torch.ones_like(value),
        -torch.ones_like(value),
    )
    surrogate = (value.abs() / float(threshold)).clamp(0.0, 1.0) * 2.0 - 1.0
    return surrogate + (hard - surrogate).detach()


class RelationCounterCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.fast_current = g34.BinaryLinear(g34.WORD_BITS, FAST_BITS)
        self.fast_memory = g34.BinaryLinear(FAST_BITS, FAST_BITS)
        self.fast_delta = g34.BinaryLinear(g34.WORD_BITS, FAST_BITS)
        self.fast_direction = g34.BinaryLinear(g34.WORD_BITS, FAST_BITS)
        self.count_word = g34.BinaryLinear(g34.WORD_BITS, COUNTER_LANES)
        self.count_relation = g34.BinaryLinear(g34.WORD_BITS, COUNTER_LANES)
        self.count_memory = g34.BinaryLinear(COUNTER_LANES, COUNTER_LANES)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        fast = torch.ones(batch, FAST_BITS, device=device)
        counts = torch.zeros(batch, COUNTER_LANES, device=device)
        return torch.cat((fast, counts), dim=-1)

    @staticmethod
    def binary_read(fast: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        sign = g34.hard_sign(counts)
        magnitude2 = threshold_plane(counts, 2)
        magnitude4 = threshold_plane(counts, 4)
        read = torch.cat((fast, sign, magnitude2, magnitude4), dim=-1)
        return read

    def forward(
        self,
        word: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        fast, counts = state.split((FAST_BITS, COUNTER_LANES), dim=-1)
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
        if self.config.second_round:
            next_counts = integer_ste(counts + evidence)
        else:
            next_counts = evidence
        next_state = torch.cat((fast_next, next_counts), dim=-1)
        read = self.binary_read(fast_next, next_counts)
        return next_state, read, {
            "relation": relation,
            "error": evidence,
            "counter_mean_abs": next_counts.abs().mean(),
            "counter_saturation": (next_counts.abs() >= COUNTER_LIMIT).float().mean(),
        }

    def eligible_ops(self) -> int:
        fast_ops = 3 * g34.WORD_BITS * FAST_BITS + FAST_BITS * FAST_BITS
        counter_ops = (
            2 * g34.WORD_BITS * COUNTER_LANES
            + COUNTER_LANES * COUNTER_LANES
        )
        return fast_ops + counter_ops


class CounterMeaningLM(BASE_MODEL):
    def __init__(self, frame_table: torch.Tensor, config: g34.CellConfig) -> None:
        super().__init__(frame_table, config)
        self.output = g34.BinaryLinear(READ_BITS, g34.FRAME_BITS)

    def eligible_xnor_ops(self) -> int:
        return (
            int(self.cell.eligible_ops())
            + READ_BITS * g34.FRAME_BITS
            + self.frame_table.size(0) * g34.FRAME_BITS
        )


def build_cell(config: g34.CellConfig) -> RelationCounterCell:
    if config.name == "direct_xnor" or config.family == "relation_counter":
        return RelationCounterCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor", "relation_counter", rotation=1, second_round=False
        ),
        g34.CellConfig(
            "relation_counter_q7", "relation_counter", rotation=1, second_round=True
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = SIMULATOR_LANES
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_44_LOCAL_BINARY_RELATION_COUNTER"
    g34.EXPERIMENT_QUESTION = (
        "Do signed low-bit counts of repeated GLIM/state relations form a stable "
        "distributional meaning signal beyond one-step binary evidence?"
    )
    g34.VERDICT_HEADER = "GLIM3 44 - BINARY RELATION COUNTER VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs
    g34.TinyGLIMMeaningLM = CounterMeaningLM


def verify_counter(device: torch.device) -> None:
    torch.manual_seed(44099)
    candidate = RelationCounterCell(candidate_configs()[1]).to(device)
    state = candidate.initial(8, device)
    word = torch.randint(0, 2, (8, g34.WORD_BITS), device=device).mul(2).sub(1).float()
    read = None
    for _ in range(20):
        state, read, _ = candidate(word, state)
    counts = state[:, FAST_BITS:]
    if counts.abs().max().item() > COUNTER_LIMIT:
        raise AssertionError("counter escaped saturation bound")
    if not torch.equal(counts, counts.round()):
        raise AssertionError("counter forward state is not integer-valued")
    if read is None or read.size(-1) != READ_BITS or not torch.all(read.abs() == 1):
        raise AssertionError("counter readout is not a binary bitplane word")
    candidate.zero_grad(set_to_none=True)
    state, read, _ = candidate(word, candidate.initial(8, device))
    read.mean().backward()
    gradients = [parameter.grad for parameter in candidate.parameters() if parameter.grad is not None]
    if not gradients or not all(torch.isfinite(gradient).all() for gradient in gradients):
        raise AssertionError("counter transition lost finite credit")
    print(
        "[VERIFY-44] q7-integer=PASS binary-read=PASS "
        f"logical-state={LOGICAL_STATE_BITS} bits read={READ_BITS} bits"
    )


def distribution_batch(
    batch: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mode = torch.randint(0, 2, (batch,), generator=generator, device=device)
    draws = torch.rand((batch, PREFIX_LENGTH), generator=generator, device=device)
    probability_two = torch.where(
        mode[:, None] == 0,
        torch.full_like(draws, 0.75),
        torch.full_like(draws, 0.25),
    )
    prefix = torch.where(
        draws < probability_two,
        torch.full_like(draws, 2, dtype=torch.long),
        torch.full_like(draws, 3, dtype=torch.long),
    )
    suffix = torch.tensor(SUFFIX_IDS, device=device, dtype=torch.long)[None].expand(batch, -1)
    target = mode + 8
    delimiter = torch.full((batch, 1), 10, device=device, dtype=torch.long)
    sequence = torch.cat((prefix, suffix, target[:, None], delimiter), dim=1)
    return sequence[:, :-1], sequence[:, 1:], target


def counter_values_from_state(state: torch.Tensor) -> torch.Tensor:
    """Return only persistent counter lanes from an experiment state tensor."""
    return state[..., FAST_BITS : FAST_BITS + COUNTER_LANES]


def train_distribution_arm(
    frame_table: torch.Tensor,
    config: g34.CellConfig,
    seed: int,
    device: torch.device,
) -> dict:
    torch.manual_seed(seed)
    model = CounterMeaningLM(frame_table, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=g34.LR, weight_decay=g34.WEIGHT_DECAY)
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    target_position = PREFIX_LENGTH + len(SUFFIX_IDS) - 1
    old_horizon = g34.CREDIT_HORIZON
    g34.CREDIT_HORIZON = 32
    try:
        for _ in range(SYNTHETIC_STEPS):
            x, y, target = distribution_batch(64, generator, device)
            optimizer.zero_grad(set_to_none=True)
            logits, frame_logits, _ = model(x)
            global_ce = F.cross_entropy(logits.flatten(0, 1), y.flatten())
            branch_ce = F.cross_entropy(logits[:, target_position], target)
            frame_loss = F.softplus(-frame_table[y] * frame_logits).mean()
            loss = global_ce + 3.0 * branch_ce + g34.FRAME_LOSS_WEIGHT * frame_loss
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), g34.MAX_GRAD)
            if not torch.isfinite(gradient).item():
                raise FloatingPointError("non-finite distribution gradient")
            optimizer.step()
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if "weight" in name:
                        parameter.clamp_(-1.0, 1.0)
        model.eval()
        evaluation = torch.Generator(device=device).manual_seed(seed + 2)
        x, _, target = distribution_batch(1024, evaluation, device)
        with torch.inference_mode():
            logits, _, states = model(x, return_states=True)
            branch = logits[:, target_position]
            prediction = branch.argmax(dim=-1)
            accuracy = float(prediction.eq(target).float().mean().item())
            bpc = float(F.cross_entropy(branch, target).item() / math.log(2.0))
            swapped = x.clone()
            prefix = swapped[:, :PREFIX_LENGTH]
            swapped[:, :PREFIX_LENGTH] = torch.where(
                prefix == 2,
                torch.full_like(prefix, 3),
                torch.full_like(prefix, 2),
            )
            swapped_logits, _, _ = model(swapped)
            switched = float(
                prediction.ne(swapped_logits[:, target_position].argmax(dim=-1))
                .float()
                .mean()
                .item()
            )
            final_counts = counter_values_from_state(states[:, target_position])
            mean_abs = float(final_counts.abs().mean().item())
            saturation = float((final_counts.abs() >= COUNTER_LIMIT).float().mean().item())
    finally:
        g34.CREDIT_HORIZON = old_horizon
    return {
        "accuracy": accuracy,
        "branch_bpc": bpc,
        "distribution_swap_switch_rate": switched,
        "counter_mean_abs": mean_abs,
        "counter_saturation": saturation,
        "steps": SYNTHETIC_STEPS,
    }


def distribution_arena(cache: Path, seed: int, device: torch.device) -> dict:
    with np.load(cache, allow_pickle=True) as stored:
        table = torch.from_numpy(stored["frame_table"].copy()).to(device).float()[:12]
    control = train_distribution_arm(table, candidate_configs()[0], seed, device)
    candidate = train_distribution_arm(table, candidate_configs()[1], seed, device)
    gain = candidate["accuracy"] - control["accuracy"]
    passed = bool(
        candidate["accuracy"] >= SYNTHETIC_ACCURACY_GATE
        and gain >= SYNTHETIC_GAIN_GATE
        and candidate["distribution_swap_switch_rate"] >= 0.70
        and candidate["counter_saturation"] <= 0.80
    )
    result = {
        "control": control,
        "candidate": candidate,
        "accuracy_gain": gain,
        "gates": {
            "candidate_accuracy": candidate["accuracy"] >= SYNTHETIC_ACCURACY_GATE,
            "accuracy_gain": gain >= SYNTHETIC_GAIN_GATE,
            "distribution_dependency": candidate["distribution_swap_switch_rate"] >= 0.70,
            "not_saturated": candidate["counter_saturation"] <= 0.80,
        },
        "passed": passed,
    }
    print(
        "[44-DISTRIBUTION] "
        f"accuracy={control['accuracy']:.3f}->{candidate['accuracy']:.3f} "
        f"gain={gain:+.3f} swap={candidate['distribution_swap_switch_rate']:.3f} "
        f"|count|={candidate['counter_mean_abs']:.2f} "
        f"sat={candidate['counter_saturation']:.3f} passed={passed}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=44000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    g34.verify_model(device)
    verify_counter(device)
    if args.self_test:
        return

    distribution = distribution_arena(args.cache, args.seed + 5000, device)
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
    payload["counter_state"] = {
        "fast_binary_bits": FAST_BITS,
        "counter_lanes": COUNTER_LANES,
        "counter_range": [-COUNTER_LIMIT, COUNTER_LIMIT],
        "counter_bitplanes_per_lane": 4,
        "logical_state_bits_per_stream": LOGICAL_STATE_BITS,
        "logical_state_bytes_per_stream": LOGICAL_STATE_BITS // 8,
        "read_bits": READ_BITS,
        "read_formula": "fast bits || counter sign || |counter|>=2 || |counter|>=4",
        "decay": False,
        "candidate_extra_integer_adds_per_token": COUNTER_LANES,
        "candidate_extra_parameters": 0,
    }
    g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
