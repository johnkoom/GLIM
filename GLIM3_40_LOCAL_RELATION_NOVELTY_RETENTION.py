#!/usr/bin/env python3
"""GLIM3_40: parameter-free relation-novelty selective retention.

The candidate writes a state bit only when the current reversible GLIM word
disagrees with its corresponding previous binary state bit. Matching positions
retain exactly. The proposal, trainable parameters, and XNOR-eligible work are
identical to the full-overwrite control; the candidate adds only a fixed binary
relation and bit select.

Before natural-corpus evaluation, both arms must learn a delayed-choice grammar
where identical recent suffixes require a cue 15 positions back. This prevents
another expensive language run for an operator that cannot preserve a simple
long-range rule.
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
DEFAULT_RESULTS = ROOT / "glim3_40_local_relation_novelty_retention_results.json"
CODE_VERSION = "GLIM3_40_LOCAL_RELATION_NOVELTY_RETENTION_V1"

SYNTHETIC_STEPS = 180
SYNTHETIC_DELAY = 15
SYNTHETIC_ACCURACY_GATE = 0.70
SYNTHETIC_GAIN_GATE = 0.05


class RelationNoveltyRetentionCell(nn.Module):
    def __init__(self, config: g34.CellConfig) -> None:
        super().__init__()
        self.config = config
        self.current = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.memory = g34.BinaryLinear(g34.STATE_BITS, g34.STATE_BITS)
        self.delta = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)
        self.direction = g34.BinaryLinear(g34.WORD_BITS, g34.STATE_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, g34.STATE_BITS, device=device)

    def forward(
        self,
        word: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        memory_word = state[:, : g34.WORD_BITS]
        relation = g34.binary_product(word, memory_word)
        direction = torch.where(relation < 0, word, memory_word)
        proposal = g34.hard_sign(
            (
                self.current(word)
                + self.memory(state)
                + self.delta(relation)
                + self.direction(direction)
            )
            / math.sqrt(4.0)
        )
        expanded_relation = torch.cat(
            (relation, torch.roll(relation, shifts=7, dims=-1)), dim=-1
        )
        if self.config.second_round:
            write = (1.0 - expanded_relation) * 0.5
            next_state = g34.hard_sign(write * proposal + (1.0 - write) * state)
        else:
            write = torch.ones_like(proposal)
            next_state = proposal
        return next_state, next_state, {
            "relation": relation,
            "error": relation,
            "write": write,
            "retained": 1.0 - write,
        }

    def eligible_ops(self) -> int:
        return 3 * g34.WORD_BITS * g34.STATE_BITS + g34.STATE_BITS * g34.STATE_BITS


def build_cell(config: g34.CellConfig) -> nn.Module:
    if config.name == "direct_xnor" or config.family == "relation_novelty":
        return RelationNoveltyRetentionCell(config)
    raise ValueError(config)


def candidate_configs() -> list[g34.CellConfig]:
    return [
        g34.CellConfig(
            "direct_xnor",
            "relation_novelty",
            rotation=1,
            second_round=False,
        ),
        g34.CellConfig(
            "relation_novelty_retain",
            "relation_novelty",
            rotation=1,
            second_round=True,
        ),
    ]


def install_experiment() -> None:
    g34.STATE_BITS = 128
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_40_LOCAL_RELATION_NOVELTY_RETENTION"
    g34.EXPERIMENT_QUESTION = (
        "Does parameter-free mismatch between the current GLIM word and previous "
        "binary state identify useful write positions and preserve delayed meaning?"
    )
    g34.VERDICT_HEADER = "GLIM3 40 - RELATION-NOVELTY RETENTION VERDICT"
    g34.build_cell = build_cell
    g34.candidate_configs = candidate_configs


def verify_transition(device: torch.device) -> None:
    torch.manual_seed(40099)
    control_config, candidate_config = candidate_configs()
    control = RelationNoveltyRetentionCell(control_config).to(device)
    candidate = RelationNoveltyRetentionCell(candidate_config).to(device)
    candidate.load_state_dict(control.state_dict(), strict=True)
    word = torch.randint(0, 2, (8, g34.WORD_BITS), device=device).mul(2).sub(1).float()
    state = torch.randint(0, 2, (8, g34.STATE_BITS), device=device).mul(2).sub(1).float()
    control_next, _, _ = control(word, state)
    candidate_next, _, debug = candidate(word, state)
    write = debug["write"]
    if not torch.equal(candidate_next[write == 0], state[write == 0]):
        raise AssertionError("matching relation bits did not retain state")
    if not torch.equal(candidate_next[write == 1], control_next[write == 1]):
        raise AssertionError("novel relation bits differ from matched proposal")
    density = float(write.mean().item())
    if not 0.35 <= density <= 0.65:
        raise AssertionError(f"degenerate relation write density: {density:.3f}")
    print(f"[VERIFY-40] exact-relation-select=PASS write-density={density:.3f}")


def synthetic_batch(
    batch: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cue = torch.randint(0, 2, (batch,), generator=generator, device=device)
    filler = torch.randint(
        2,
        8,
        (batch, SYNTHETIC_DELAY - 1),
        generator=generator,
        device=device,
    )
    target = cue + 8
    delimiter = torch.full((batch,), 10, device=device, dtype=torch.long)
    sequence = torch.cat(
        (cue[:, None], filler, target[:, None], delimiter[:, None]), dim=1
    )
    return sequence[:, :-1], sequence[:, 1:], target


def train_synthetic_arm(
    frame_table: torch.Tensor,
    config: g34.CellConfig,
    seed: int,
    device: torch.device,
) -> dict:
    torch.manual_seed(seed)
    model = g34.TinyGLIMMeaningLM(frame_table, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=g34.LR, weight_decay=g34.WEIGHT_DECAY)
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    target_position = SYNTHETIC_DELAY - 1
    old_horizon = g34.CREDIT_HORIZON
    g34.CREDIT_HORIZON = 32
    try:
        for step in range(1, SYNTHETIC_STEPS + 1):
            x, y, target = synthetic_batch(64, generator, device)
            optimizer.zero_grad(set_to_none=True)
            logits, frame_logits, _ = model(x)
            global_ce = F.cross_entropy(logits.flatten(0, 1), y.flatten())
            branch_ce = F.cross_entropy(logits[:, target_position], target)
            frame_loss = F.softplus(-frame_table[y] * frame_logits).mean()
            loss = global_ce + 3.0 * branch_ce + g34.FRAME_LOSS_WEIGHT * frame_loss
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), g34.MAX_GRAD)
            if not torch.isfinite(gradient).item():
                raise FloatingPointError("non-finite delayed-choice gradient")
            optimizer.step()
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if "weight" in name:
                        parameter.clamp_(-1.0, 1.0)
        model.eval()
        eval_generator = torch.Generator(device=device).manual_seed(seed + 2)
        x, _, target = synthetic_batch(1024, eval_generator, device)
        with torch.inference_mode():
            logits, _, states = model(x, return_states=True)
            branch = logits[:, target_position]
            accuracy = float(branch.argmax(dim=-1).eq(target).float().mean().item())
            bpc = float(F.cross_entropy(branch, target).item() / math.log(2.0))
            cue_flip_x = x.clone()
            cue_flip_x[:, 0] = 1 - cue_flip_x[:, 0]
            flipped_logits, _, _ = model(cue_flip_x)
            switched = float(
                branch.argmax(dim=-1).ne(flipped_logits[:, target_position].argmax(dim=-1))
                .float()
                .mean()
                .item()
            )
            state_change = float(
                torch.sign(states[:, target_position])
                .ne(torch.sign(states[:, target_position - 1]))
                .float()
                .mean()
                .item()
            )
    finally:
        g34.CREDIT_HORIZON = old_horizon
    return {
        "accuracy": accuracy,
        "branch_bpc": bpc,
        "cue_flip_switch_rate": switched,
        "terminal_state_change": state_change,
        "steps": SYNTHETIC_STEPS,
    }


def synthetic_delayed_choice(
    cache: Path,
    seed: int,
    device: torch.device,
) -> dict:
    with np.load(cache, allow_pickle=True) as stored:
        full_table = torch.from_numpy(stored["frame_table"].copy()).to(device).float()
    frame_table = full_table[:12]
    control = train_synthetic_arm(frame_table, candidate_configs()[0], seed, device)
    candidate = train_synthetic_arm(frame_table, candidate_configs()[1], seed, device)
    gain = candidate["accuracy"] - control["accuracy"]
    passed = bool(
        candidate["accuracy"] >= SYNTHETIC_ACCURACY_GATE
        and gain >= SYNTHETIC_GAIN_GATE
        and candidate["cue_flip_switch_rate"] >= 0.70
    )
    result = {
        "control": control,
        "candidate": candidate,
        "accuracy_gain": gain,
        "gates": {
            "candidate_accuracy": candidate["accuracy"] >= SYNTHETIC_ACCURACY_GATE,
            "accuracy_gain": gain >= SYNTHETIC_GAIN_GATE,
            "cue_dependency": candidate["cue_flip_switch_rate"] >= 0.70,
        },
        "passed": passed,
    }
    print(
        "[40-SYNTHETIC] "
        f"accuracy={control['accuracy']:.3f}->{candidate['accuracy']:.3f} "
        f"gain={gain:+.3f} cue-switch={candidate['cue_flip_switch_rate']:.3f} "
        f"passed={passed}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=40000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    install_experiment()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    g34.verify_model(device)
    verify_transition(device)
    if args.self_test:
        return

    synthetic = synthetic_delayed_choice(args.cache, args.seed + 5000, device)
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
        "write": "current GLIM word disagrees with corresponding prior state bit",
        "retain": "matching relation bit",
        "decay": False,
        "candidate_extra_parameters": 0,
        "candidate_extra_xnor": 0,
        "candidate_extra_bit_selects_per_token": g34.STATE_BITS,
    }
    g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
