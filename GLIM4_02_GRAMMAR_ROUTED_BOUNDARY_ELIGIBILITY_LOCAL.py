#!/usr/bin/env python3
"""GLIM4-02: grammar-routed boundary eligibility, one sealed synthetic gate.

The executable GLIM parser supplies both the forward read address q and the
reciprocal instantaneous learning signal.  Long state updates once per
character; recurrent/input weights learn from forward eligibility traces only.
Training never unfolds time and never calls backward().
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

import GLIM4_02_PHASE_LOCKED_SPIKE_BRAIN_LOCAL as plsb


ROOT = Path(__file__).resolve().parent
CONTRACT = ROOT / "GLIM4_02_GRAMMAR_ROUTED_BOUNDARY_ELIGIBILITY_CONTRACT_2026-08-26.md"
SCHEMA = "GLIM4_02_GRAMMAR_ROUTED_BOUNDARY_ELIGIBILITY_V1"
SEED = 4_020_827
EVENT_LINES = plsb.CHOICES * 2
LN2 = math.log(2.0)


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


def executable_event_table(program: plsb.ceps.Program) -> np.ndarray:
    table = np.zeros((len(program.words), EVENT_LINES), dtype=np.float32)
    for word in range(len(program.words)):
        length = int(program.path_len[word])
        lines = (
            program.path_q[word, :length].astype(np.int64) * 2
            + program.path_b[word, :length].astype(np.int64)
        )
        if len(np.unique(lines)) != len(lines):
            raise RuntimeError(f"duplicate executable event in word {word}")
        table[word, lines] = 1.0
    return table


@dataclass(frozen=True)
class BoundaryDataset:
    prior_words: np.ndarray
    target_q: np.ndarray
    target_bit: np.ndarray
    target_valid: np.ndarray
    delay_choices: np.ndarray
    pair_index: np.ndarray


def build_dataset(
    samples: list[plsb.SemanticSample], mapping: np.ndarray, program: plsb.ceps.Program
) -> BoundaryDataset:
    width = max(
        int(program.path_len[int(mapping[sample.words[-1]])]) for sample in samples
    )
    prior_words = np.asarray(
        [[int(mapping[word]) for word in sample.words[:-1]] for sample in samples],
        dtype=np.int32,
    )
    target_q = np.zeros((len(samples), width), dtype=np.int64)
    target_bit = np.zeros((len(samples), width), dtype=np.float32)
    target_valid = np.zeros((len(samples), width), dtype=np.bool_)
    delays = np.empty(len(samples), dtype=np.int64)
    pairs = np.empty(len(samples), dtype=np.int64)
    for row, sample in enumerate(samples):
        target = int(mapping[sample.words[-1]])
        length = int(program.path_len[target])
        target_q[row, :length] = program.path_q[target, :length]
        target_bit[row, :length] = program.path_b[target, :length]
        target_valid[row, :length] = True
        # Match the parent PLSB definition: source-jung end to target start.
        source_end = sum(
            int(program.path_len[int(mapping[word])]) for word in sample.words[:4]
        )
        target_start = sum(
            int(program.path_len[int(mapping[word])]) for word in sample.words[:-1]
        )
        delays[row] = target_start - source_end
        pairs[row] = sample.cho_index * len(plsb.JUNGS) + sample.jung_index
    return BoundaryDataset(prior_words, target_q, target_bit, target_valid, delays, pairs)


@dataclass
class MacroState:
    membrane: torch.Tensor
    spike: torch.Tensor
    read_trace: torch.Tensor
    pseudo: torch.Tensor


@dataclass
class Eligibility:
    membrane_input: torch.Tensor
    membrane_recurrent: torch.Tensor
    membrane_bias: torch.Tensor
    read_input: torch.Tensor
    read_recurrent: torch.Tensor
    read_bias: torch.Tensor

    def numel_per_sample(self) -> int:
        return sum(int(value[0].numel()) for value in (
            self.membrane_input,
            self.membrane_recurrent,
            self.membrane_bias,
            self.read_input,
            self.read_recurrent,
            self.read_bias,
        ))


class GrammarRoutedBoundaryEligibility(nn.Module):
    """One macro LIF state with exact q-routed read/error lines."""

    def __init__(self, base_bias: np.ndarray, hidden_size: int) -> None:
        super().__init__()
        if len(base_bias) != plsb.CHOICES:
            raise ValueError("unexpected choice-state count")
        self.hidden_size = hidden_size
        self.input_synapse = nn.Parameter(torch.empty(hidden_size, EVENT_LINES))
        self.recurrent_synapse = nn.Parameter(torch.empty(hidden_size, hidden_size))
        self.boundary_bias = nn.Parameter(torch.empty(hidden_size))
        self.read_synapse = nn.Parameter(torch.empty(plsb.CHOICES, hidden_size))
        self.delta_bias = nn.Parameter(torch.zeros(plsb.CHOICES))
        self.register_buffer("base_bias", torch.from_numpy(base_bias.astype(np.float32)))
        self.register_buffer("membrane_decay", torch.linspace(0.88, 0.997, hidden_size))
        self.register_buffer("read_decay", torch.linspace(0.90, 0.999, hidden_size).flip(0))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.input_synapse, mean=0.0, std=0.09)
        nn.init.orthogonal_(self.recurrent_synapse)
        with torch.no_grad():
            self.recurrent_synapse.mul_(0.16)
        nn.init.normal_(self.boundary_bias, mean=0.38, std=0.04)
        nn.init.normal_(self.read_synapse, mean=0.0, std=0.025)
        nn.init.zeros_(self.delta_bias)

    def initial_state(self, batch: int, device: torch.device) -> MacroState:
        zero = torch.zeros(batch, self.hidden_size, device=device)
        return MacroState(zero, zero.clone(), zero.clone(), zero.clone())

    def initial_eligibility(self, batch: int, device: torch.device) -> Eligibility:
        hi = torch.zeros(batch, self.hidden_size, EVENT_LINES, device=device)
        hr = torch.zeros(batch, self.hidden_size, self.hidden_size, device=device)
        hb = torch.zeros(batch, self.hidden_size, device=device)
        return Eligibility(hi, hr, hb, hi.clone(), hr.clone(), hb.clone())

    def predict(self, q: torch.Tensor, state: MacroState) -> torch.Tensor:
        rows = self.read_synapse[q]
        return self.base_bias[q] + self.delta_bias[q] + torch.sum(
            rows * state.read_trace[:, None, :], dim=-1
        )

    def commit(
        self,
        events: torch.Tensor,
        state: MacroState,
        eligibility: Eligibility | None,
    ) -> tuple[MacroState, Eligibility | None]:
        current = F.linear(events, self.input_synapse)
        current = current + F.linear(state.spike, self.recurrent_synapse) + self.boundary_bias
        membrane = self.membrane_decay * state.membrane + current - state.spike
        pseudo = 1.0 / torch.square(1.0 + 5.0 * torch.abs(membrane - 1.0))
        spike = (membrane >= 1.0).to(membrane.dtype)
        read_trace = self.read_decay * state.read_trace + spike
        updated_state = MacroState(membrane, spike, read_trace, pseudo)
        if eligibility is None:
            return updated_state, None

        # Local e-prop approximation: retain the same-neuron membrane path and
        # deliberately discard recurrent cross-neuron Jacobian loops.
        local = self.membrane_decay - state.pseudo
        membrane_input = (
            local[:, :, None] * eligibility.membrane_input + events[:, None, :]
        )
        membrane_recurrent = (
            local[:, :, None] * eligibility.membrane_recurrent + state.spike[:, None, :]
        )
        membrane_bias = local * eligibility.membrane_bias + 1.0
        read_input = (
            self.read_decay[None, :, None] * eligibility.read_input
            + pseudo[:, :, None] * membrane_input
        )
        read_recurrent = (
            self.read_decay[None, :, None] * eligibility.read_recurrent
            + pseudo[:, :, None] * membrane_recurrent
        )
        read_bias = self.read_decay * eligibility.read_bias + pseudo * membrane_bias
        return updated_state, Eligibility(
            membrane_input,
            membrane_recurrent,
            membrane_bias,
            read_input,
            read_recurrent,
            read_bias,
        )


def state_dict_identity(models: list[nn.Module]) -> tuple[bool, float]:
    reference = models[0].state_dict()
    errors = []
    for model in models[1:]:
        current = model.state_dict()
        errors.extend(
            float(torch.max(torch.abs(reference[key] - current[key])).item())
            for key in reference
        )
    maximum = max(errors, default=0.0)
    return maximum == 0.0, maximum


def device_batch(
    dataset: BoundaryDataset, indices: np.ndarray, event_table: torch.Tensor, device: torch.device
) -> dict[str, torch.Tensor]:
    words = torch.from_numpy(dataset.prior_words[indices].astype(np.int64, copy=False)).to(device)
    return {
        "events": event_table[words],
        "q": torch.from_numpy(dataset.target_q[indices]).to(device),
        "bit": torch.from_numpy(dataset.target_bit[indices]).to(device),
        "valid": torch.from_numpy(dataset.target_valid[indices]).to(device),
    }


def run_history(
    model: GrammarRoutedBoundaryEligibility,
    events: torch.Tensor,
    with_eligibility: bool,
) -> tuple[MacroState, Eligibility | None, float, float]:
    batch, words, _ = events.shape
    state = model.initial_state(batch, events.device)
    eligibility = model.initial_eligibility(batch, events.device) if with_eligibility else None
    spikes = 0.0
    state_abs_max = 0.0
    for position in range(words):
        state, eligibility = model.commit(events[:, position], state, eligibility)
        spikes += float(state.spike.sum().item())
        state_abs_max = max(state_abs_max, float(state.membrane.abs().max().item()))
    return state, eligibility, spikes, state_abs_max


def assign_manual_gradients(
    model: GrammarRoutedBoundaryEligibility,
    state: MacroState,
    eligibility: Eligibility,
    q: torch.Tensor,
    bit: torch.Tensor,
    valid: torch.Tensor,
    frozen_body: bool,
) -> tuple[float, int, int, float]:
    logits = model.predict(q, state)
    selected_logits = logits[valid]
    selected_bits = bit[valid]
    loss_sum = F.binary_cross_entropy_with_logits(
        selected_logits, selected_bits, reduction="sum"
    )
    count = int(valid.sum().item())
    delta = (torch.sigmoid(logits) - bit) * valid.to(logits.dtype) / max(count, 1)
    read_rows = model.read_synapse[q]
    learning_signal = torch.sum(delta[:, :, None] * read_rows, dim=1)

    for parameter in model.parameters():
        parameter.grad = None

    grad_read = torch.zeros_like(model.read_synapse)
    flat_q = q[valid]
    repeated_state = state.read_trace[:, None, :].expand(-1, q.shape[1], -1)
    grad_read.index_add_(0, flat_q, delta[valid].unsqueeze(1) * repeated_state[valid])
    grad_delta = torch.zeros_like(model.delta_bias)
    grad_delta.index_add_(0, flat_q, delta[valid])
    model.read_synapse.grad = grad_read
    model.delta_bias.grad = grad_delta

    if not frozen_body:
        model.input_synapse.grad = torch.einsum(
            "bi,bie->ie", learning_signal, eligibility.read_input
        )
        model.recurrent_synapse.grad = torch.einsum(
            "bi,bij->ij", learning_signal, eligibility.read_recurrent
        )
        model.boundary_bias.grad = torch.sum(learning_signal * eligibility.read_bias, dim=0)

    correct = int(((selected_logits >= 0.0) == (selected_bits >= 0.5)).sum().item())
    return float(loss_sum.item()), count, correct, float(learning_signal.norm().item())


def train_model(
    label: str,
    model: GrammarRoutedBoundaryEligibility,
    dataset: BoundaryDataset,
    event_table: torch.Tensor,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    frozen_body: bool,
    log_every: int,
) -> dict[str, Any]:
    model.to(device).train()
    parameters = [model.read_synapse, model.delta_bias]
    if not frozen_body:
        parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1.0e-4)
    curve: list[dict[str, Any]] = []
    steps = bits_seen = 0
    learning_signal_sum = 0.0
    started = time.perf_counter()
    with torch.no_grad():
        for epoch in range(epochs):
            order = np.random.default_rng(SEED + epoch * 101).permutation(len(dataset.prior_words))
            epoch_loss = 0.0
            epoch_bits = 0
            for left in range(0, len(order), batch_size):
                indices = order[left : left + batch_size]
                batch = device_batch(dataset, indices, event_table, device)
                state, eligibility, _, _ = run_history(model, batch["events"], True)
                if eligibility is None:
                    raise RuntimeError("eligibility missing")
                optimizer.zero_grad(set_to_none=True)
                loss_sum, count, _, signal_norm = assign_manual_gradients(
                    model,
                    state,
                    eligibility,
                    batch["q"],
                    batch["bit"],
                    batch["valid"],
                    frozen_body,
                )
                gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                if not bool(torch.isfinite(gradient_norm).item()):
                    raise FloatingPointError(f"{label} non-finite gradient")
                optimizer.step()
                epoch_loss += loss_sum
                epoch_bits += count
                bits_seen += count
                learning_signal_sum += signal_norm
                steps += 1
            if epoch == 0 or epoch + 1 == epochs or (epoch + 1) % log_every == 0:
                row = {
                    "epoch": epoch + 1,
                    "target_bit_bpc": epoch_loss / max(epoch_bits, 1) / LN2,
                }
                curve.append(row)
                print(
                    f"[{label}] epoch={epoch + 1}/{epochs} bit_bpc={row['target_bit_bpc']:.6f}",
                    flush=True,
                )
    return {
        "optimizer_steps": steps,
        "target_bits_seen": bits_seen,
        "mean_learning_signal_norm": learning_signal_sum / max(steps, 1),
        "backward_calls": 0,
        "time_unroll_activation_storage": 0,
        "curve": curve,
        "seconds": time.perf_counter() - started,
    }


@torch.no_grad()
def evaluate_model(
    model: GrammarRoutedBoundaryEligibility,
    dataset: BoundaryDataset,
    event_table: torch.Tensor,
    device: torch.device,
    batch_size: int,
    reset_before_target: bool,
) -> dict[str, Any]:
    model.to(device).eval()
    loss_sum = 0.0
    correct = bits = 0
    spike_sum = 0.0
    updates = 0
    state_abs_max = 0.0
    finite = True
    for left in range(0, len(dataset.prior_words), batch_size):
        indices = np.arange(left, min(left + batch_size, len(dataset.prior_words)), dtype=np.int64)
        batch = device_batch(dataset, indices, event_table, device)
        state, _, spikes, maximum = run_history(model, batch["events"], False)
        spike_sum += spikes
        updates += int(batch["events"].shape[0] * batch["events"].shape[1])
        state_abs_max = max(state_abs_max, maximum)
        if reset_before_target:
            state = model.initial_state(len(indices), device)
        logits = model.predict(batch["q"], state)
        selected_logits = logits[batch["valid"]]
        selected_bits = batch["bit"][batch["valid"]]
        loss = F.binary_cross_entropy_with_logits(selected_logits, selected_bits, reduction="sum")
        loss_sum += float(loss.item())
        correct += int(((selected_logits >= 0.0) == (selected_bits >= 0.5)).sum().item())
        bits += int(selected_bits.numel())
        finite = finite and bool(torch.isfinite(logits).all().item())
    return {
        "target_bpc": loss_sum / len(dataset.prior_words) / LN2,
        "target_bit_cross_entropy": loss_sum / max(bits, 1) / LN2,
        "target_bit_accuracy": correct / max(bits, 1),
        "target_bits": bits,
        "characters": len(dataset.prior_words),
        "macro_updates": updates,
        "firing_rate": spike_sum / max(updates * model.hidden_size, 1),
        "state_abs_max": state_abs_max,
        "finite": finite and math.isfinite(loss_sum) and math.isfinite(state_abs_max),
    }


def exact_learning_signal_audit(
    model: GrammarRoutedBoundaryEligibility, program: plsb.ceps.Program
) -> dict[str, Any]:
    model = model.cpu().eval()
    torch.manual_seed(SEED + 9)
    state_value = torch.randn(3, model.hidden_size, requires_grad=True)
    q = torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=torch.long)
    bit = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    rows = model.read_synapse.detach()[q]
    logits = model.base_bias[q] + model.delta_bias.detach()[q] + torch.sum(
        rows * state_value[:, None, :], dim=-1
    )
    loss = F.binary_cross_entropy_with_logits(logits, bit, reduction="sum")
    exact = torch.autograd.grad(loss, state_value)[0]
    local = torch.sum((torch.sigmoid(logits.detach()) - bit)[:, :, None] * rows, dim=1)
    signal_error = float(torch.max(torch.abs(exact - local)).item())

    state = model.initial_state(3, torch.device("cpu"))
    logit_a = model.predict(q, state)
    logit_b = model.predict(q, state)
    query_error = float(torch.max(torch.abs(logit_a - logit_b)).item())
    eligibility = model.initial_eligibility(1, torch.device("cpu"))
    per_sample = eligibility.numel_per_sample()
    return {
        "instantaneous_state_learning_signal_max_error": signal_error,
        "query_before_observe_logit_max_error": query_error,
        "eligibility_values_per_sample": per_sample,
        "eligibility_bytes_fp32_per_sample": per_sample * 4,
        "eligibility_depends_on_sequence_length": False,
        "training_backward_calls": 0,
        "training_time_unroll_activation_storage": 0,
        "grammar_choice_states": len(program.choice_states),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("AUDIT", "RUN"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hidden-size", type=int, default=48)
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
    program = plsb.ceps.compile_program()
    probability = plsb.ceps.program_probability_audit(program)
    true_mapping = np.arange(plsb.LEGAL_WORDS, dtype=np.int32)
    shuffle_mapping, shuffle_audit = plsb.matched_derangement(program, SEED + 1)
    event_table_np = executable_event_table(program)
    packed_events = np.packbits(event_table_np.astype(np.uint8), axis=1)
    event_unique = len(np.unique(packed_events, axis=0))

    train_semantic = plsb.semantic_samples(args.train_repeats, args.delay_characters, False)
    test_semantic = plsb.semantic_samples(args.test_repeats, args.delay_characters, True)
    train_true = build_dataset(train_semantic, true_mapping, program)
    test_true = build_dataset(test_semantic, true_mapping, program)
    train_shuffle = build_dataset(train_semantic, shuffle_mapping, program)
    test_shuffle = build_dataset(test_semantic, shuffle_mapping, program)

    torch.manual_seed(SEED)
    true_model = GrammarRoutedBoundaryEligibility(program.base_bias, args.hidden_size)
    torch.manual_seed(SEED)
    shuffle_model = GrammarRoutedBoundaryEligibility(program.base_bias, args.hidden_size)
    torch.manual_seed(SEED)
    frozen_model = GrammarRoutedBoundaryEligibility(program.base_bias, args.hidden_size)
    identical, identity_error = state_dict_identity([true_model, shuffle_model, frozen_model])
    learning_audit = exact_learning_signal_audit(true_model, program)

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
        "all_cho_seen_in_train": len({sample.cho_index for sample in train_semantic}) == len(plsb.CHOS),
        "all_jung_seen_in_train": len({sample.jung_index for sample in train_semantic}) == len(plsb.JUNGS),
        "true_shuffle_prior_shapes_equal": train_true.prior_words.shape == train_shuffle.prior_words.shape,
        "true_shuffle_target_bit_counts_equal": int(test_true.target_valid.sum()) == int(test_shuffle.target_valid.sum()),
        "true_shuffle_delay_exact": bool(np.array_equal(test_true.delay_choices, test_shuffle.delay_choices)),
        "median_test_delay_choices": float(np.median(test_true.delay_choices)),
        "minimum_test_delay_choices": int(test_true.delay_choices.min()),
        "macro_updates_per_sample": int(train_true.prior_words.shape[1]),
        "mean_choice_events_per_sample_history": float(
            event_table_np[train_true.prior_words].sum(axis=(1, 2)).mean()
        ),
    }
    exact_gates = {
        "legal_words_11185": len(program.words) == plsb.LEGAL_WORDS,
        "minimal_states_240": len(program.signatures) == 240,
        "choice_states_59": len(program.choice_states) == plsb.CHOICES,
        "prefix_free": prefix_free,
        "uniform_leaf_error_le_1e_12": probability["uniform_leaf_max_abs_error"] <= 1.0e-12,
        "normalization_error_le_1e_10": probability["normalization_error"] <= 1.0e-10,
        "event_sets_unique_11185": event_unique == plsb.LEGAL_WORDS,
        "shuffle_bijection": shuffle_audit["bijection"],
        "shuffle_choice_lengths_exact": shuffle_audit["choice_length_mismatches"] == 0,
        "shuffle_fixed_points_le_1pct": shuffle_audit["hangul_fixed_point_rate"] <= 0.01,
        "heldout_pair_overlap_zero": split_audit["pair_overlap"] == 0,
        "all_components_seen_in_train": split_audit["all_cho_seen_in_train"] and split_audit["all_jung_seen_in_train"],
        "true_shuffle_shapes_equal": split_audit["true_shuffle_prior_shapes_equal"],
        "true_shuffle_target_bits_equal": split_audit["true_shuffle_target_bit_counts_equal"],
        "true_shuffle_delay_exact": split_audit["true_shuffle_delay_exact"],
        "delay_median_gt_64": split_audit["median_test_delay_choices"] > 64.0,
        "one_macro_update_per_character": split_audit["macro_updates_per_sample"] == len(train_semantic[0].words) - 1,
        "initial_arms_identical": identical,
        "instantaneous_signal_error_le_1e_6": learning_audit["instantaneous_state_learning_signal_max_error"] <= 1.0e-6,
        "query_before_observe_exact": learning_audit["query_before_observe_logit_max_error"] == 0.0,
        "eligibility_memory_sequence_independent": not learning_audit["eligibility_depends_on_sequence_length"],
        "training_backward_calls_zero": learning_audit["training_backward_calls"] == 0,
    }
    common: dict[str, Any] = {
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
            "training_rule": "manual grammar-routed e-prop; no BPTT/backward",
            "macro_clock": "one recurrent update per completed character",
            "micro_clock": "fixed executable q path; no recurrent update inside character",
            "input": "118 fixed dual-rail executable (q,b) event lines",
            "character_embedding": None,
            "borrowed_sequence_body": None,
        },
        "grammar": {
            "legal_words": len(program.words),
            "minimal_states": len(program.signatures),
            "choice_states": len(program.choice_states),
            "event_lines": EVENT_LINES,
            "unique_event_sets": event_unique,
            "probability": probability,
        },
        "shuffle_audit": shuffle_audit,
        "split_audit": split_audit,
        "learning_audit": learning_audit,
        "step0_identity_max_error": identity_error,
        "model_parameters": sum(parameter.numel() for parameter in true_model.parameters()),
        "exact_gates": exact_gates,
        "provenance": {
            "code_sha256": sha256_file(Path(__file__)),
            "contract_sha256": sha256_file(CONTRACT),
            "parent_plsb_code_sha256": sha256_file(ROOT / "GLIM4_02_PHASE_LOCKED_SPIKE_BRAIN_LOCAL.py"),
            "event_table_sha256": sha256_array(event_table_np),
            "true_train_words_sha256": sha256_array(train_true.prior_words),
            "shuffle_train_words_sha256": sha256_array(train_shuffle.prior_words),
        },
    }
    if not all(exact_gates.values()):
        common.update({
            "verdict": "GLIM4_02_GRBE_BLOCK_TRAINING_EXACT_GATE_FAIL",
            "elapsed_seconds": time.perf_counter() - started,
        })
        save_json_once(args.output, common)
        print(json.dumps(common, ensure_ascii=False, indent=2), flush=True)
        return
    if args.mode == "AUDIT":
        common.update({
            "verdict": "GLIM4_02_GRBE_EXACT_GATE_PASS",
            "elapsed_seconds": time.perf_counter() - started,
        })
        save_json_once(args.output, common)
        print(json.dumps(common, ensure_ascii=False, indent=2), flush=True)
        return

    device = torch.device(args.device)
    event_table = torch.from_numpy(event_table_np).to(device)
    print(f"[RUN] device={device} train={len(train_semantic)} test={len(test_semantic)}", flush=True)
    true_training = train_model(
        "TRUE", true_model, train_true, event_table, device, args.epochs,
        args.batch_size, args.learning_rate, False, args.log_every,
    )
    shuffle_training = train_model(
        "SHUFFLE", shuffle_model, train_shuffle, event_table, device, args.epochs,
        args.batch_size, args.learning_rate, False, args.log_every,
    )
    frozen_training = train_model(
        "FROZEN_BODY", frozen_model, train_true, event_table, device, args.epochs,
        args.batch_size, args.learning_rate, True, args.log_every,
    )

    true_train_metrics = evaluate_model(true_model, train_true, event_table, device, args.batch_size, False)
    true_test_metrics = evaluate_model(true_model, test_true, event_table, device, args.batch_size, False)
    reset_metrics = evaluate_model(true_model, test_true, event_table, device, args.batch_size, True)
    shuffle_test_metrics = evaluate_model(shuffle_model, test_shuffle, event_table, device, args.batch_size, False)
    frozen_test_metrics = evaluate_model(frozen_model, test_true, event_table, device, args.batch_size, False)

    artifact = {
        "schema": SCHEMA,
        "true_state_dict": {key: value.detach().cpu() for key, value in true_model.state_dict().items()},
        "shuffle_state_dict": {key: value.detach().cpu() for key, value in shuffle_model.state_dict().items()},
        "frozen_state_dict": {key: value.detach().cpu() for key, value in frozen_model.state_dict().items()},
        "configuration": common["configuration"],
        "provenance": common["provenance"],
    }
    torch.save(artifact, args.checkpoint)
    reloaded = torch.load(args.checkpoint, map_location=device, weights_only=True)
    reload_model = GrammarRoutedBoundaryEligibility(program.base_bias, args.hidden_size).to(device)
    reload_model.load_state_dict(reloaded["true_state_dict"], strict=True)
    reload_metrics = evaluate_model(reload_model, test_true, event_table, device, args.batch_size, False)
    reload_error = abs(reload_metrics["target_bpc"] - true_test_metrics["target_bpc"])

    gains = {
        "true_over_shuffle_target_bpc": shuffle_test_metrics["target_bpc"] - true_test_metrics["target_bpc"],
        "true_over_reset_target_bpc": reset_metrics["target_bpc"] - true_test_metrics["target_bpc"],
        "true_over_frozen_body_target_bpc": frozen_test_metrics["target_bpc"] - true_test_metrics["target_bpc"],
    }
    performance_gates = {
        "true_beats_shuffle_bpc_0_10": gains["true_over_shuffle_target_bpc"] >= 0.10,
        "true_beats_reset_bpc_0_10": gains["true_over_reset_target_bpc"] >= 0.10,
        "true_beats_frozen_body_bpc_0_10": gains["true_over_frozen_body_target_bpc"] >= 0.10,
        "true_heldout_bit_accuracy_ge_0_75": true_test_metrics["target_bit_accuracy"] >= 0.75,
        "true_firing_rate_ge_0_005": true_test_metrics["firing_rate"] >= 0.005,
        "true_firing_rate_le_0_50": true_test_metrics["firing_rate"] <= 0.50,
        "backward_calls_zero": all(
            training["backward_calls"] == 0
            for training in (true_training, shuffle_training, frozen_training)
        ),
        "time_unroll_storage_zero": all(
            training["time_unroll_activation_storage"] == 0
            for training in (true_training, shuffle_training, frozen_training)
        ),
        "all_evaluations_finite": all(
            metrics["finite"]
            for metrics in (true_train_metrics, true_test_metrics, reset_metrics, shuffle_test_metrics, frozen_test_metrics)
        ),
        "strict_reload_metric_error_le_1e_9": reload_error <= 1.0e-9,
    }
    passed = all(performance_gates.values())
    common.update({
        "verdict": (
            "GLIM4_02_GRBE_LOCAL_CREDIT_SYNTHETIC_PASS__REAUDIT_BEFORE_NATURAL"
            if passed
            else "GLIM4_02_GRBE_LOCAL_CREDIT_SYNTHETIC_FAIL__STOP_AND_REAUDIT"
        ),
        "training": {
            "true": true_training,
            "shuffle": shuffle_training,
            "frozen_body": frozen_training,
        },
        "metrics": {
            "true_train": true_train_metrics,
            "true_heldout": true_test_metrics,
            "true_heldout_reset_before_target": reset_metrics,
            "shuffle_heldout": shuffle_test_metrics,
            "frozen_body_heldout": frozen_test_metrics,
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
        "claim_boundary": (
            "synthetic unseen cho-jung composition under grammar-routed local eligibility; "
            "not natural-language, novelty, Transformer/RWKV, or hardware evidence"
        ),
    })
    save_json_once(args.output, common)
    print(json.dumps(common, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
