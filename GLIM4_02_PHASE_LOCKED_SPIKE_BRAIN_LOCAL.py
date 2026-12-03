#!/usr/bin/env python3
"""GLIM4-02: one sealed phase-locked recurrent spike-brain capacity gate.

This is not a language-model promotion run.  It asks one narrower question:
can an event-by-event spiking body preserve canonical GLIM component structure
across more than 64 executable choices and compose an unseen syllable?
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM4_01_CEPS_ONE_EXPERIMENT_LOCAL as ceps
from glim_encoder import compose_syllable


ROOT = Path(__file__).resolve().parent
CONTRACT = ROOT / "GLIM4_02_PHASE_LOCKED_SPIKE_BRAIN_CONTRACT_2026-08-26.md"
SCHEMA = "GLIM4_02_PHASE_LOCKED_SPIKE_BRAIN_V1"
SEED = 4_020_826
LEGAL_HANGUL = 11_172
LEGAL_WORDS = 11_185
CHOICES = 59

CHOS = ("ㄱ", "ㄴ", "ㄷ", "ㄹ", "ㅁ", "ㅂ", "ㅅ", "ㅈ")
JUNGS = ("ㅏ", "ㅓ", "ㅗ", "ㅜ", "ㅡ", "ㅣ", "ㅐ", "ㅔ")
FIXED_SOURCE_JUNG = "ㅛ"
FIXED_SOURCE_CHO = "ㅎ"
DISTRACTOR_CHOS = ("ㅋ", "ㅌ", "ㅍ")
DISTRACTOR_JUNGS = ("ㅑ", "ㅕ", "ㅠ")
MARK_CHO = LEGAL_HANGUL + 0
MARK_JUNG = LEGAL_HANGUL + 1
MARK_QUERY = LEGAL_HANGUL + 2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def save_json_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def word_id(character: str) -> int:
    if len(character) != 1 or not 0xAC00 <= ord(character) <= 0xD7A3:
        raise ValueError(f"not a legal Hangul syllable: {character!r}")
    return ord(character) - 0xAC00


def matched_derangement(program: ceps.Program, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Derange all Hangul codewords within exact executable-choice length."""
    mapping = np.arange(LEGAL_WORDS, dtype=np.int32)
    rng = np.random.default_rng(seed)
    for length in sorted(set(int(value) for value in program.path_len[:LEGAL_HANGUL])):
        group = np.flatnonzero(program.path_len[:LEGAL_HANGUL] == length).astype(np.int32)
        if len(group) < 2:
            raise RuntimeError(f"cannot derange singleton choice length {length}")
        shuffled = group[rng.permutation(len(group))]
        mapping[shuffled] = np.roll(shuffled, 1)
    source_lengths = program.path_len
    mapped_lengths = program.path_len[mapping]
    fixed = int(np.count_nonzero(mapping[:LEGAL_HANGUL] == np.arange(LEGAL_HANGUL)))
    return mapping, {
        "bijection": bool(len(np.unique(mapping)) == LEGAL_WORDS),
        "choice_length_mismatches": int(np.count_nonzero(source_lengths != mapped_lengths)),
        "hangul_fixed_points": fixed,
        "hangul_fixed_point_rate": float(fixed / LEGAL_HANGUL),
        "specials_identity": bool(np.array_equal(mapping[LEGAL_HANGUL:], np.arange(LEGAL_HANGUL, LEGAL_WORDS))),
        "mapping_sha256": sha256_array(mapping),
    }


@dataclass(frozen=True)
class SemanticSample:
    words: tuple[int, ...]
    cho_index: int
    jung_index: int
    repeat: int


@dataclass(frozen=True)
class EventDataset:
    q: np.ndarray
    bit: np.ndarray
    boundary: np.ndarray
    valid: np.ndarray
    score: np.ndarray
    reset_before: np.ndarray
    delay_choices: np.ndarray
    pair_index: np.ndarray


def semantic_samples(repeats: int, delay_characters: int, heldout: bool) -> list[SemanticSample]:
    distractors = tuple(
        word_id(compose_syllable(cho, jung, ""))
        for cho in DISTRACTOR_CHOS
        for jung in DISTRACTOR_JUNGS
    )
    samples: list[SemanticSample] = []
    for cho_index, cho in enumerate(CHOS):
        for jung_index, jung in enumerate(JUNGS):
            is_heldout = ((cho_index + 2 * jung_index) % 4) == 0
            if is_heldout != heldout:
                continue
            source_cho = word_id(compose_syllable(cho, FIXED_SOURCE_JUNG, ""))
            source_jung = word_id(compose_syllable(FIXED_SOURCE_CHO, jung, ""))
            target = word_id(compose_syllable(cho, jung, ""))
            for repeat in range(repeats):
                local_seed = SEED + cho_index * 100_003 + jung_index * 1_009 + repeat * 17
                rng = np.random.default_rng(local_seed)
                delay = tuple(int(value) for value in rng.choice(distractors, size=delay_characters, replace=True))
                words = (MARK_CHO, source_cho, MARK_JUNG, source_jung, *delay, MARK_QUERY, target)
                samples.append(SemanticSample(words, cho_index, jung_index, repeat))
    return samples


def encode_samples(
    samples: list[SemanticSample], mapping: np.ndarray, program: ceps.Program
) -> EventDataset:
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]] = []
    maximum = 0
    for sample in samples:
        q_parts: list[np.ndarray] = []
        bit_parts: list[np.ndarray] = []
        boundary_parts: list[np.ndarray] = []
        score_parts: list[np.ndarray] = []
        source_jung_end = 0
        target_start = 0
        for position, raw_word in enumerate(sample.words):
            mapped_word = int(mapping[raw_word])
            length = int(program.path_len[mapped_word])
            q_part = program.path_q[mapped_word, :length].astype(np.int64, copy=True)
            bit_part = program.path_b[mapped_word, :length].astype(np.float32, copy=True)
            boundary_part = np.zeros(length, dtype=np.float32)
            boundary_part[-1] = 1.0
            score_part = np.full(length, position == len(sample.words) - 1, dtype=np.bool_)
            q_parts.append(q_part)
            bit_parts.append(bit_part)
            boundary_parts.append(boundary_part)
            score_parts.append(score_part)
            current_end = sum(len(part) for part in q_parts)
            if position == 3:
                source_jung_end = current_end
            if position == len(sample.words) - 1:
                target_start = current_end - length
        q = np.concatenate(q_parts)
        bit = np.concatenate(bit_parts)
        boundary = np.concatenate(boundary_parts)
        score = np.concatenate(score_parts)
        reset_before = np.zeros(len(q), dtype=np.bool_)
        reset_before[target_start] = True
        delay = target_start - source_jung_end
        pair = sample.cho_index * len(JUNGS) + sample.jung_index
        rows.append((q, bit, boundary, score, reset_before, delay, pair))
        maximum = max(maximum, len(q))

    count = len(rows)
    q_all = np.zeros((count, maximum), dtype=np.int64)
    bit_all = np.zeros((count, maximum), dtype=np.float32)
    boundary_all = np.zeros((count, maximum), dtype=np.float32)
    valid_all = np.zeros((count, maximum), dtype=np.bool_)
    score_all = np.zeros((count, maximum), dtype=np.bool_)
    reset_all = np.zeros((count, maximum), dtype=np.bool_)
    delays = np.empty(count, dtype=np.int64)
    pairs = np.empty(count, dtype=np.int64)
    for row, (q, bit, boundary, score, reset, delay, pair) in enumerate(rows):
        length = len(q)
        q_all[row, :length] = q
        bit_all[row, :length] = bit
        boundary_all[row, :length] = boundary
        valid_all[row, :length] = True
        score_all[row, :length] = score
        reset_all[row, :length] = reset
        delays[row] = delay
        pairs[row] = pair
    return EventDataset(q_all, bit_all, boundary_all, valid_all, score_all, reset_all, delays, pairs)


class BinarySpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, value: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(value)
        return (value >= 0.0).to(value.dtype)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        (value,) = ctx.saved_tensors
        surrogate = 1.0 / torch.square(1.0 + 5.0 * torch.abs(value))
        return (gradient * surrogate,)


@dataclass
class SpikeState:
    membrane: torch.Tensor
    adaptation: torch.Tensor
    spike: torch.Tensor
    read_trace: torch.Tensor


class PhaseLockedSpikeBrain(nn.Module):
    """Program-counter-routed ALIF body; no character embedding or borrowed RNN."""

    def __init__(self, base_bias: np.ndarray, hidden_size: int) -> None:
        super().__init__()
        if len(base_bias) != CHOICES:
            raise ValueError("unexpected choice-state count")
        self.hidden_size = hidden_size
        self.event_synapse = nn.Parameter(torch.empty(CHOICES * 2, hidden_size))
        self.boundary_synapse = nn.Parameter(torch.empty(hidden_size))
        self.recurrent_synapse = nn.Parameter(torch.empty(hidden_size, hidden_size))
        self.read_synapse = nn.Parameter(torch.empty(CHOICES, hidden_size))
        self.delta_bias = nn.Parameter(torch.zeros(CHOICES))
        self.register_buffer("base_bias", torch.from_numpy(base_bias.astype(np.float32)))
        self.register_buffer("membrane_decay", torch.linspace(0.82, 0.997, hidden_size))
        self.register_buffer("adaptation_decay", torch.linspace(0.90, 0.999, hidden_size))
        self.register_buffer("read_decay", torch.linspace(0.80, 0.997, hidden_size).flip(0))
        self.register_buffer("base_threshold", torch.ones(hidden_size))
        self.register_buffer("adaptation_gain", torch.linspace(0.05, 0.30, hidden_size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.event_synapse, mean=0.20, std=0.22)
        nn.init.normal_(self.boundary_synapse, mean=0.0, std=0.08)
        nn.init.orthogonal_(self.recurrent_synapse)
        with torch.no_grad():
            self.recurrent_synapse.mul_(0.18)
        nn.init.normal_(self.read_synapse, mean=0.0, std=0.03)
        nn.init.zeros_(self.delta_bias)

    def initial_state(self, batch: int, device: torch.device, dtype: torch.dtype) -> SpikeState:
        zero = torch.zeros(batch, self.hidden_size, device=device, dtype=dtype)
        return SpikeState(zero, zero.clone(), zero.clone(), zero.clone())

    @staticmethod
    def apply_reset(state: SpikeState, reset: torch.Tensor) -> SpikeState:
        keep = (~reset).to(state.membrane.dtype).unsqueeze(1)
        return SpikeState(
            state.membrane * keep,
            state.adaptation * keep,
            state.spike * keep,
            state.read_trace * keep,
        )

    def predict(self, q: torch.Tensor, state: SpikeState) -> torch.Tensor:
        routed_read = self.read_synapse[q]
        return self.base_bias[q] + self.delta_bias[q] + torch.sum(routed_read * state.read_trace, dim=1)

    def observe(
        self, q: torch.Tensor, bit: torch.Tensor, boundary: torch.Tensor, state: SpikeState
    ) -> SpikeState:
        event = q * 2 + bit.long()
        current = self.event_synapse[event] + boundary.unsqueeze(1) * self.boundary_synapse
        current = current + F.linear(state.spike, self.recurrent_synapse)
        threshold = self.base_threshold + self.adaptation_gain * state.adaptation
        membrane = self.membrane_decay * state.membrane + current - state.spike * threshold
        spike = BinarySpike.apply(membrane - threshold)
        adaptation = self.adaptation_decay * state.adaptation + state.spike
        read_trace = self.read_decay * state.read_trace + spike
        return SpikeState(membrane, adaptation, spike, read_trace)

    @staticmethod
    def keep_valid(previous: SpikeState, updated: SpikeState, valid: torch.Tensor) -> SpikeState:
        use = valid.to(previous.membrane.dtype).unsqueeze(1)
        keep = 1.0 - use
        return SpikeState(
            updated.membrane * use + previous.membrane * keep,
            updated.adaptation * use + previous.adaptation * keep,
            updated.spike * use + previous.spike * keep,
            updated.read_trace * use + previous.read_trace * keep,
        )

    def forward(
        self,
        q: torch.Tensor,
        bit: torch.Tensor,
        boundary: torch.Tensor,
        valid: torch.Tensor,
        reset_before: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, steps = q.shape
        state = self.initial_state(batch, q.device, self.event_synapse.dtype)
        logits: list[torch.Tensor] = []
        spike_sum = torch.zeros((), device=q.device, dtype=self.event_synapse.dtype)
        state_abs_max = torch.zeros((), device=q.device, dtype=self.event_synapse.dtype)
        for step in range(steps):
            if reset_before is not None:
                state = self.apply_reset(state, reset_before[:, step])
            logits.append(self.predict(q[:, step], state))
            updated = self.observe(q[:, step], bit[:, step], boundary[:, step], state)
            state = self.keep_valid(state, updated, valid[:, step])
            spike_sum = spike_sum + torch.sum(state.spike * valid[:, step].unsqueeze(1))
            state_abs_max = torch.maximum(state_abs_max, torch.max(torch.abs(state.membrane)))
        return torch.stack(logits, dim=1), spike_sum, state_abs_max


def to_device(dataset: EventDataset, indices: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "q": torch.from_numpy(dataset.q[indices]).to(device=device, non_blocking=True),
        "bit": torch.from_numpy(dataset.bit[indices]).to(device=device, non_blocking=True),
        "boundary": torch.from_numpy(dataset.boundary[indices]).to(device=device, non_blocking=True),
        "valid": torch.from_numpy(dataset.valid[indices]).to(device=device, non_blocking=True),
        "score": torch.from_numpy(dataset.score[indices]).to(device=device, non_blocking=True),
        "reset_before": torch.from_numpy(dataset.reset_before[indices]).to(device=device, non_blocking=True),
    }


def state_identity(left: nn.Module, right: nn.Module) -> tuple[bool, float]:
    errors = [
        float(torch.max(torch.abs(left.state_dict()[key] - right.state_dict()[key])).item())
        for key in left.state_dict()
    ]
    maximum = max(errors, default=0.0)
    return maximum == 0.0, maximum


def exact_model_audit(
    model: PhaseLockedSpikeBrain, dataset: EventDataset
) -> dict[str, Any]:
    device = torch.device("cpu")
    model = model.to(device).eval()
    state = model.initial_state(3, device, model.event_synapse.dtype)
    q = torch.tensor([0, 17, 58], dtype=torch.long)
    zeros = torch.zeros(3)
    ones = torch.ones(3)
    boundary = torch.zeros(3)
    logit_zero = model.predict(q, state)
    next_zero = model.observe(q, zeros, boundary, state)
    logit_one = model.predict(q, state)
    next_one = model.observe(q, ones, boundary, state)
    current_logit_error = float(torch.max(torch.abs(logit_zero - logit_one)).item())
    next_state_difference = float(torch.max(torch.abs(next_zero.membrane - next_one.membrane)).item())

    first = np.asarray([0], dtype=np.int64)
    pair = np.asarray([0, min(1, len(dataset.q) - 1)], dtype=np.int64)
    one = to_device(dataset, first, device)
    two = to_device(dataset, pair, device)
    with torch.no_grad():
        logits_one, spikes_one, maximum_one = model(
            one["q"], one["bit"], one["boundary"], one["valid"]
        )
        logits_two, _, _ = model(two["q"], two["bit"], two["boundary"], two["valid"])
    valid_length = int(dataset.valid[0].sum())
    batch_error = float(torch.max(torch.abs(logits_one[0, :valid_length] - logits_two[0, :valid_length])).item())
    finite = bool(
        torch.isfinite(logits_one).all().item()
        and torch.isfinite(spikes_one).item()
        and torch.isfinite(maximum_one).item()
    )
    return {
        "query_before_observe_current_logit_max_error": current_logit_error,
        "observed_bit_changes_next_membrane_max": next_state_difference,
        "single_vs_batch_logit_max_error": batch_error,
        "finite": finite,
    }


def train_model(
    model: PhaseLockedSpikeBrain,
    dataset: EventDataset,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    log_every: int,
) -> dict[str, Any]:
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1.0e-4)
    curve: list[dict[str, float | int]] = []
    step = 0
    for epoch in range(epochs):
        order = np.random.default_rng(SEED + epoch * 101).permutation(len(dataset.q))
        epoch_loss = 0.0
        epoch_bits = 0
        for left in range(0, len(order), batch_size):
            indices = order[left : left + batch_size]
            batch = to_device(dataset, indices, device)
            optimizer.zero_grad(set_to_none=True)
            logits, _, _ = model(batch["q"], batch["bit"], batch["boundary"], batch["valid"])
            selected_logits = logits[batch["score"]]
            selected_bits = batch["bit"][batch["score"]]
            loss = F.binary_cross_entropy_with_logits(selected_logits, selected_bits)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            count = int(selected_bits.numel())
            epoch_loss += float(loss.item()) * count
            epoch_bits += count
            step += 1
        if epoch == 0 or epoch + 1 == epochs or (epoch + 1) % log_every == 0:
            row = {"epoch": epoch + 1, "target_bit_nats": epoch_loss / epoch_bits}
            curve.append(row)
            print(f"[TRAIN] epoch={epoch + 1}/{epochs} target_bit_nats={row['target_bit_nats']:.6f}", flush=True)
    return {"optimizer_steps": step, "curve": curve}


def evaluate_model(
    model: PhaseLockedSpikeBrain,
    dataset: EventDataset,
    device: torch.device,
    batch_size: int,
    reset_at_target: bool,
) -> dict[str, Any]:
    model.to(device).eval()
    loss_sum = 0.0
    correct = 0
    target_bits = 0
    valid_events = 0
    spike_sum = 0.0
    state_abs_max = 0.0
    finite = True
    with torch.no_grad():
        for left in range(0, len(dataset.q), batch_size):
            indices = np.arange(left, min(left + batch_size, len(dataset.q)), dtype=np.int64)
            batch = to_device(dataset, indices, device)
            reset = batch["reset_before"] if reset_at_target else None
            logits, spikes, maximum = model(
                batch["q"], batch["bit"], batch["boundary"], batch["valid"], reset
            )
            selected_logits = logits[batch["score"]]
            selected_bits = batch["bit"][batch["score"]]
            losses = F.binary_cross_entropy_with_logits(selected_logits, selected_bits, reduction="sum")
            loss_sum += float(losses.item())
            correct += int(((selected_logits >= 0.0) == (selected_bits >= 0.5)).sum().item())
            target_bits += int(selected_bits.numel())
            valid_events += int(batch["valid"].sum().item())
            spike_sum += float(spikes.item())
            state_abs_max = max(state_abs_max, float(maximum.item()))
            finite = finite and bool(torch.isfinite(logits).all().item()) and math.isfinite(float(spikes.item()))
    return {
        "target_bpc": loss_sum / (len(dataset.q) * math.log(2.0)),
        "target_bit_cross_entropy": loss_sum / (target_bits * math.log(2.0)),
        "target_bit_accuracy": correct / target_bits,
        "target_bits": target_bits,
        "characters": len(dataset.q),
        "firing_rate": spike_sum / (valid_events * model.hidden_size),
        "state_abs_max": state_abs_max,
        "finite": finite and math.isfinite(loss_sum) and math.isfinite(state_abs_max),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("AUDIT", "RUN"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--train-repeats", type=int, default=8)
    parser.add_argument("--test-repeats", type=int, default=8)
    parser.add_argument("--delay-characters", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2.0e-3)
    parser.add_argument("--log-every", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() or (args.checkpoint is not None and args.checkpoint.exists()):
        raise FileExistsError("refusing to overwrite output or checkpoint")
    if args.mode == "RUN" and args.checkpoint is None:
        raise ValueError("--checkpoint is required in RUN mode")
    started = time.perf_counter()
    torch.manual_seed(SEED)
    np.random.seed(SEED & 0xFFFF_FFFF)
    program = ceps.compile_program()
    probability = ceps.program_probability_audit(program)
    shuffled_mapping, shuffle_audit = matched_derangement(program, SEED + 1)
    true_mapping = np.arange(LEGAL_WORDS, dtype=np.int32)

    train_semantic = semantic_samples(args.train_repeats, args.delay_characters, heldout=False)
    test_semantic = semantic_samples(args.test_repeats, args.delay_characters, heldout=True)
    train_true = encode_samples(train_semantic, true_mapping, program)
    test_true = encode_samples(test_semantic, true_mapping, program)
    train_shuffle = encode_samples(train_semantic, shuffled_mapping, program)
    test_shuffle = encode_samples(test_semantic, shuffled_mapping, program)

    prefix_free = all(
        not right.startswith(left)
        for left, right in zip(sorted(program.words)[:-1], sorted(program.words)[1:], strict=True)
    )
    split_audit = {
        "train_samples": len(train_semantic),
        "test_samples": len(test_semantic),
        "train_unique_pairs": int(len(np.unique(train_true.pair_index))),
        "test_unique_pairs": int(len(np.unique(test_true.pair_index))),
        "pair_overlap": int(len(set(train_true.pair_index.tolist()) & set(test_true.pair_index.tolist()))),
        "all_cho_seen_in_train": len({sample.cho_index for sample in train_semantic}) == len(CHOS),
        "all_jung_seen_in_train": len({sample.jung_index for sample in train_semantic}) == len(JUNGS),
        "true_shuffle_train_shapes_equal": train_true.q.shape == train_shuffle.q.shape,
        "true_shuffle_test_shapes_equal": test_true.q.shape == test_shuffle.q.shape,
        "true_shuffle_delay_exact": bool(np.array_equal(test_true.delay_choices, test_shuffle.delay_choices)),
        "median_test_delay_choices": float(np.median(test_true.delay_choices)),
        "minimum_test_delay_choices": int(test_true.delay_choices.min()),
        "true_target_bit_count": int(test_true.score.sum()),
        "shuffle_target_bit_count": int(test_shuffle.score.sum()),
    }

    torch.manual_seed(SEED)
    true_model = PhaseLockedSpikeBrain(program.base_bias, args.hidden_size)
    torch.manual_seed(SEED)
    shuffle_model = PhaseLockedSpikeBrain(program.base_bias, args.hidden_size)
    identical, identity_error = state_identity(true_model, shuffle_model)
    model_audit = exact_model_audit(true_model, test_true)
    exact_gates = {
        "legal_words_11185": len(program.words) == LEGAL_WORDS,
        "minimal_states_240": len(program.signatures) == 240,
        "choice_states_59": len(program.choice_states) == CHOICES,
        "prefix_free": prefix_free,
        "uniform_leaf_error_le_1e_12": probability["uniform_leaf_max_abs_error"] <= 1.0e-12,
        "normalization_error_le_1e_10": probability["normalization_error"] <= 1.0e-10,
        "shuffle_bijection": shuffle_audit["bijection"],
        "shuffle_choice_lengths_exact": shuffle_audit["choice_length_mismatches"] == 0,
        "shuffle_fixed_points_le_1pct": shuffle_audit["hangul_fixed_point_rate"] <= 0.01,
        "shuffle_specials_identity": shuffle_audit["specials_identity"],
        "heldout_pair_overlap_zero": split_audit["pair_overlap"] == 0,
        "all_components_seen_in_train": split_audit["all_cho_seen_in_train"] and split_audit["all_jung_seen_in_train"],
        "true_shuffle_shapes_equal": split_audit["true_shuffle_train_shapes_equal"] and split_audit["true_shuffle_test_shapes_equal"],
        "true_shuffle_delay_exact": split_audit["true_shuffle_delay_exact"],
        "delay_median_gt_64": split_audit["median_test_delay_choices"] > 64.0,
        "target_bit_counts_equal": split_audit["true_target_bit_count"] == split_audit["shuffle_target_bit_count"],
        "arm_step0_state_identity": identical,
        "query_before_observe_logit_exact": model_audit["query_before_observe_current_logit_max_error"] == 0.0,
        "observed_bit_changes_next_state": model_audit["observed_bit_changes_next_membrane_max"] > 0.0,
        "single_batch_error_le_1e_6": model_audit["single_vs_batch_logit_max_error"] <= 1.0e-6,
        "initial_forward_finite": model_audit["finite"],
    }
    common = {
        "schema": SCHEMA,
        "mode": args.mode,
        "configuration": {
            "hidden_size": args.hidden_size,
            "epochs": args.epochs,
            "train_repeats": args.train_repeats,
            "test_repeats": args.test_repeats,
            "delay_characters": args.delay_characters,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "training_rule": "surrogate-gradient BPTT capacity ceiling only",
            "input": "compiler choice-state q plus observed dual-rail bit and boundary spike",
            "borrowed_sequence_body": None,
            "character_embedding": None,
        },
        "grammar": {
            "legal_words": len(program.words),
            "minimal_states": len(program.signatures),
            "choice_states": len(program.choice_states),
            "probability": probability,
        },
        "shuffle_audit": shuffle_audit,
        "split_audit": split_audit,
        "model_audit": model_audit,
        "step0_identity_max_error": identity_error,
        "model_parameters": sum(parameter.numel() for parameter in true_model.parameters()),
        "exact_gates": exact_gates,
        "provenance": {
            "code_sha256": sha256_file(Path(__file__)),
            "contract_sha256": sha256_file(CONTRACT),
            "ceps_code_sha256": sha256_file(ROOT / "GLIM4_01_CEPS_ONE_EXPERIMENT_LOCAL.py"),
            "grammar_code_sha256": sha256_file(ROOT / "GLIM_GACTM_STATIC_COMPILER_AUDIT.py"),
            "true_train_q_sha256": sha256_array(train_true.q),
            "shuffle_train_q_sha256": sha256_array(train_shuffle.q),
            "true_test_q_sha256": sha256_array(test_true.q),
            "shuffle_test_q_sha256": sha256_array(test_shuffle.q),
        },
    }
    if not all(exact_gates.values()):
        common.update({
            "verdict": "GLIM4_02_BLOCK_TRAINING_EXACT_GATE_FAIL",
            "elapsed_seconds": time.perf_counter() - started,
        })
        save_json_once(args.output, common)
        print(json.dumps(common, ensure_ascii=False, indent=2), flush=True)
        return
    if args.mode == "AUDIT":
        common.update({
            "verdict": "GLIM4_02_EXACT_GATE_PASS",
            "elapsed_seconds": time.perf_counter() - started,
        })
        save_json_once(args.output, common)
        print(json.dumps(common, ensure_ascii=False, indent=2), flush=True)
        return

    device = torch.device(args.device)
    print(f"[RUN] device={device} train={len(train_semantic)} test={len(test_semantic)}", flush=True)
    true_training = train_model(
        true_model, train_true, device, args.epochs, args.batch_size, args.learning_rate, args.log_every
    )
    shuffle_training = train_model(
        shuffle_model, train_shuffle, device, args.epochs, args.batch_size, args.learning_rate, args.log_every
    )
    true_train_metrics = evaluate_model(true_model, train_true, device, args.batch_size, False)
    true_test_metrics = evaluate_model(true_model, test_true, device, args.batch_size, False)
    reset_test_metrics = evaluate_model(true_model, test_true, device, args.batch_size, True)
    shuffle_train_metrics = evaluate_model(shuffle_model, train_shuffle, device, args.batch_size, False)
    shuffle_test_metrics = evaluate_model(shuffle_model, test_shuffle, device, args.batch_size, False)

    artifact = {
        "schema": SCHEMA,
        "true_state_dict": {key: value.detach().cpu() for key, value in true_model.state_dict().items()},
        "shuffle_state_dict": {key: value.detach().cpu() for key, value in shuffle_model.state_dict().items()},
        "configuration": common["configuration"],
        "provenance": common["provenance"],
    }
    torch.save(artifact, args.checkpoint)
    reloaded = torch.load(args.checkpoint, map_location=device, weights_only=True)
    reload_model = PhaseLockedSpikeBrain(program.base_bias, args.hidden_size).to(device)
    reload_model.load_state_dict(reloaded["true_state_dict"], strict=True)
    reload_metrics = evaluate_model(reload_model, test_true, device, args.batch_size, False)
    reload_error = abs(reload_metrics["target_bpc"] - true_test_metrics["target_bpc"])

    gains = {
        "true_over_shuffle_target_bpc": shuffle_test_metrics["target_bpc"] - true_test_metrics["target_bpc"],
        "true_over_reset_target_bpc": reset_test_metrics["target_bpc"] - true_test_metrics["target_bpc"],
    }
    performance_gates = {
        "true_beats_shuffle_bpc_0_10": gains["true_over_shuffle_target_bpc"] >= 0.10,
        "true_beats_reset_bpc_0_10": gains["true_over_reset_target_bpc"] >= 0.10,
        "true_heldout_bit_accuracy_ge_0_75": true_test_metrics["target_bit_accuracy"] >= 0.75,
        "true_firing_rate_ge_0_005": true_test_metrics["firing_rate"] >= 0.005,
        "true_firing_rate_le_0_50": true_test_metrics["firing_rate"] <= 0.50,
        "delay_median_gt_64": split_audit["median_test_delay_choices"] > 64.0,
        "all_evaluations_finite": all(
            metrics["finite"]
            for metrics in (true_train_metrics, true_test_metrics, reset_test_metrics, shuffle_train_metrics, shuffle_test_metrics)
        ),
        "strict_reload_metric_error_le_1e_9": reload_error <= 1.0e-9,
    }
    passed = all(performance_gates.values())
    common.update({
        "verdict": (
            "GLIM4_02_SYNTHETIC_CAPACITY_GATE_PASS__REAUDIT_BEFORE_NATURAL"
            if passed
            else "GLIM4_02_SYNTHETIC_CAPACITY_GATE_FAIL__STOP_AND_REAUDIT"
        ),
        "training": {"true": true_training, "shuffle": shuffle_training},
        "metrics": {
            "true_train": true_train_metrics,
            "true_heldout": true_test_metrics,
            "true_heldout_reset_before_target": reset_test_metrics,
            "shuffle_train": shuffle_train_metrics,
            "shuffle_heldout": shuffle_test_metrics,
            "strict_reload_true_heldout": reload_metrics,
        },
        "gains": gains,
        "performance_gates": performance_gates,
        "artifact": {
            "path": str(args.checkpoint.resolve()),
            "sha256": sha256_file(args.checkpoint),
            "strict_load": True,
            "reload_target_bpc_abs_error": reload_error,
        },
        "elapsed_seconds": time.perf_counter() - started,
    })
    save_json_once(args.output, common)
    print(json.dumps(common, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
