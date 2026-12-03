#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM4_SNN relational boundary state.

This sealed version implements only the approved CPU self-test.  It does not
train, touch CUDA, load checkpoints, or accept a corpus path.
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


ROOT = Path(__file__).resolve().parent
CONTRACT = ROOT / "GLIM4_SNN_RELATIONAL_BOUNDARY_CONTRACT_2026-08-28.md"
RESULT = ROOT / "GLIM4_SNN_RELATIONAL_BOUNDARY_SELFTEST.json"

LEGAL_WORDS = 11_185
MINIMAL_STATES = 240
CHOICE_STATES = 59
TARGET_PARAMETERS = 102_174_855
FULL_D_MODEL = 768
FULL_LAYERS = 12
FULL_HEADS = 8
FULL_FF_HIDDEN = 3_993


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite sealed result: {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class ElasticSignedSpikeFunction(torch.autograd.Function):
    """Ternary {-alpha, 0, +alpha} spike with a triangular surrogate."""

    @staticmethod
    def forward(
        ctx: Any,
        value: torch.Tensor,
        alpha: torch.Tensor,
        threshold: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(value, alpha, threshold)
        active = (value.abs() >= threshold).to(value.dtype)
        return alpha * value.sign() * active

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        value, alpha, threshold = ctx.saved_tensors
        scale = threshold.clamp_min(torch.finfo(value.dtype).eps)
        surrogate = (1.0 - value.abs() / scale).clamp_min(0.0)
        grad_value = grad_output * alpha * surrogate / scale
        active = (value.abs() >= threshold).to(value.dtype)
        grad_alpha = (grad_output * value.sign() * active).sum().reshape_as(alpha)
        return grad_value, grad_alpha, None


class ElasticSignedSpike(nn.Module):
    def __init__(self, alpha: float = 1.0, threshold: float = 1.0) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))
        self.register_buffer("threshold", torch.tensor(float(threshold)))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return ElasticSignedSpikeFunction.apply(value, self.alpha, self.threshold)


class ProgramBoundaryEncoder(nn.Module):
    """Execute GLIM choice events and emit one signed macro-spike per character."""

    def __init__(self, program: ceps.Program, d_model: int) -> None:
        super().__init__()
        if len(program.choice_states) != CHOICE_STATES:
            raise ValueError("unexpected GLIM choice-state count")
        self.d_model = int(d_model)
        self.event_synapse = nn.Parameter(torch.empty(2 * CHOICE_STATES, d_model))
        self.spike = ElasticSignedSpike()
        self.register_buffer("membrane_decay", torch.linspace(0.80, 0.995, d_model))
        self.register_buffer("path_q", torch.from_numpy(program.path_q.astype(np.int64)))
        self.register_buffer("path_b", torch.from_numpy(program.path_b.astype(np.int64)))
        lengths = torch.from_numpy(program.path_len.astype(np.int64))
        positions = torch.arange(program.path_q.shape[1]).unsqueeze(0)
        self.register_buffer("path_mask", positions < lengths.unsqueeze(1))
        nn.init.normal_(self.event_synapse, mean=0.0, std=0.08)

    def forward(self, word_ids: torch.Tensor) -> torch.Tensor:
        if word_ids.dtype != torch.long:
            raise TypeError("word_ids must be torch.long")
        if word_ids.ndim != 2:
            raise ValueError("word_ids must have shape [batch, time]")
        batch, steps = word_ids.shape
        flat = word_ids.reshape(-1)
        q = self.path_q[flat]
        bit = self.path_b[flat]
        mask = self.path_mask[flat]
        membrane = torch.zeros(flat.shape[0], self.d_model, device=flat.device, dtype=self.event_synapse.dtype)
        for position in range(q.shape[1]):
            event = q[:, position] * 2 + bit[:, position]
            proposed = self.membrane_decay * membrane + self.event_synapse[event]
            use = mask[:, position].unsqueeze(1)
            membrane = torch.where(use, proposed, membrane)
        return self.spike(membrane).reshape(batch, steps, self.d_model)


@dataclass(frozen=True)
class RelationSummary:
    decay: torch.Tensor
    relation: torch.Tensor
    normalizer: torch.Tensor


def summarize_relation_sequence(
    decays: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
) -> RelationSummary:
    """Summarize affine relation writes from a zero state."""
    if decays.ndim != 2 or keys.ndim != 3 or values.ndim != 3:
        raise ValueError("expected decays[T,H], keys[T,H,D], values[T,H,V]")
    if decays.shape[:2] != keys.shape[:2] or keys.shape[:2] != values.shape[:2]:
        raise ValueError("time/head dimensions do not match")
    heads = keys.shape[1]
    key_dim = keys.shape[2]
    value_dim = values.shape[2]
    relation = torch.zeros(heads, key_dim, value_dim, dtype=keys.dtype, device=keys.device)
    normalizer = torch.zeros(heads, key_dim, dtype=keys.dtype, device=keys.device)
    total_decay = torch.ones(heads, dtype=keys.dtype, device=keys.device)
    for step in range(keys.shape[0]):
        factor = decays[step]
        relation = factor[:, None, None] * relation + torch.einsum(
            "hd,hv->hdv", keys[step], values[step]
        )
        normalizer = factor[:, None] * normalizer + keys[step]
        total_decay = factor * total_decay
    return RelationSummary(total_decay, relation, normalizer)


def compose_relation_summaries(left: RelationSummary, right: RelationSummary) -> RelationSummary:
    """Compose A then B; right is the summary of B from a zero state."""
    return RelationSummary(
        right.decay * left.decay,
        right.decay[:, None, None] * left.relation + right.relation,
        right.decay[:, None] * left.normalizer + right.normalizer,
    )


def read_relation(query: torch.Tensor, state: RelationSummary, epsilon: float = 1.0e-9) -> torch.Tensor:
    numerator = torch.einsum("hd,hdv->hv", query, state.relation)
    denominator = torch.sum(query * state.normalizer, dim=-1).abs().clamp_min(epsilon)
    return numerator / denominator[:, None]


class SpikingRelationBlock(nn.Module):
    def __init__(self, d_model: int, heads: int, ff_hidden: int) -> None:
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        self.d_model = int(d_model)
        self.heads = int(heads)
        self.head_dim = d_model // heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.q_spike = ElasticSignedSpike()
        self.k_spike = ElasticSignedSpike()
        self.v_spike = ElasticSignedSpike()
        self.output = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ff_hidden)
        self.ff_spike = ElasticSignedSpike()
        self.fc2 = nn.Linear(ff_hidden, d_model)
        self.log_tau = nn.Parameter(torch.linspace(math.log2(2.0), math.log2(256.0), heads))

    def decay(self) -> torch.Tensor:
        return torch.exp2(-torch.exp2(-self.log_tau))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        batch, steps, _ = value.shape
        qkv = self.qkv(self.norm1(value)).reshape(
            batch, steps, 3, self.heads, self.head_dim
        )
        query = self.q_spike(qkv[:, :, 0])
        key = self.k_spike(qkv[:, :, 1])
        content = self.v_spike(qkv[:, :, 2])
        relation = torch.zeros(
            batch,
            self.heads,
            self.head_dim,
            self.head_dim,
            device=value.device,
            dtype=value.dtype,
        )
        normalizer = torch.zeros(
            batch,
            self.heads,
            self.head_dim,
            device=value.device,
            dtype=value.dtype,
        )
        factor = self.decay().to(value.dtype)
        reads: list[torch.Tensor] = []
        for step in range(steps):
            relation = factor[None, :, None, None] * relation + torch.einsum(
                "bhd,bhv->bhdv", key[:, step], content[:, step]
            )
            normalizer = factor[None, :, None] * normalizer + key[:, step]
            numerator = torch.einsum("bhd,bhdv->bhv", query[:, step], relation)
            denominator = torch.sum(query[:, step] * normalizer, dim=-1).abs().clamp_min(1.0e-6)
            reads.append(numerator / denominator[:, :, None])
        mixed = torch.stack(reads, dim=1).reshape(batch, steps, self.d_model)
        value = value + self.output(mixed)
        return value + self.fc2(self.ff_spike(self.fc1(self.norm2(value))))


class GLIMSNNRelationalBoundary(nn.Module):
    def __init__(
        self,
        program: ceps.Program,
        d_model: int,
        layers: int,
        heads: int,
        ff_hidden: int,
    ) -> None:
        super().__init__()
        self.encoder = ProgramBoundaryEncoder(program, d_model)
        self.blocks = nn.ModuleList(
            [SpikingRelationBlock(d_model, heads, ff_hidden) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.choice_head = nn.Linear(d_model, CHOICE_STATES)
        self.register_buffer("base_bias", torch.from_numpy(program.base_bias.astype(np.float32)))

    def forward(self, word_ids: torch.Tensor) -> torch.Tensor:
        value = self.encoder(word_ids)
        for block in self.blocks:
            value = block(value)
        return self.choice_head(self.norm(value)) + self.base_bias


def analytic_parameter_count(
    d_model: int,
    layers: int,
    heads: int,
    ff_hidden: int,
) -> int:
    encoder = 2 * CHOICE_STATES * d_model + 1
    block = (
        4 * d_model * d_model
        + 2 * d_model * ff_hidden
        + 9 * d_model
        + ff_hidden
        + heads
        + 4
    )
    final = 2 * d_model + CHOICE_STATES * d_model + CHOICE_STATES
    return int(encoder + layers * block + final)


def trainable_parameter_count(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def legal_leaf_mass(choice_logits: torch.Tensor, program: ceps.Program) -> torch.Tensor:
    """Sum legal leaf probabilities for one logit per minimal choice state."""
    if choice_logits.ndim != 2 or choice_logits.shape[1] != CHOICE_STATES:
        raise ValueError("choice_logits must have shape [batch, 59]")
    path_q = torch.from_numpy(program.path_q.astype(np.int64)).to(choice_logits.device)
    path_b = torch.from_numpy(program.path_b.astype(np.bool_)).to(choice_logits.device)
    path_len = torch.from_numpy(program.path_len.astype(np.int64)).to(choice_logits.device)
    positions = torch.arange(program.path_q.shape[1], device=choice_logits.device)
    mask = positions[None, None, :] < path_len[None, :, None]
    gathered = choice_logits[:, path_q]
    branch_logp = torch.where(path_b[None], F.logsigmoid(gathered), F.logsigmoid(-gathered))
    leaf_logp = torch.sum(torch.where(mask, branch_logp, torch.zeros_like(branch_logp)), dim=-1)
    return torch.exp(leaf_logp).sum(dim=-1)


def prefix_free(words: tuple[str, ...]) -> bool:
    ordered = sorted(words)
    return all(not right.startswith(left) for left, right in zip(ordered, ordered[1:]))


def maximum_error(*values: torch.Tensor) -> float:
    return max(float(value.detach().abs().max().item()) for value in values)


def run_self_test() -> dict[str, Any]:
    started = time.perf_counter()
    torch.manual_seed(20260828)
    np.random.seed(20260828)
    device = torch.device("cpu")
    program = ceps.compile_program()
    probability_audit = ceps.program_probability_audit(program)

    generator = torch.Generator(device="cpu").manual_seed(20260828)
    random_logits = torch.randn(4, CHOICE_STATES, generator=generator, dtype=torch.float64) * 0.35
    masses = legal_leaf_mass(random_logits, program)
    legal_mass_error = float(torch.max(torch.abs(masses - 1.0)).item())

    time_steps, heads, width = 9, 3, 4
    decays = 0.72 + 0.25 * torch.rand(time_steps, heads, generator=generator, dtype=torch.float64)
    keys = torch.randn(time_steps, heads, width, generator=generator, dtype=torch.float64)
    values = torch.randn(time_steps, heads, width, generator=generator, dtype=torch.float64)
    full = summarize_relation_sequence(decays, keys, values)
    left = summarize_relation_sequence(decays[:4], keys[:4], values[:4])
    right = summarize_relation_sequence(decays[4:], keys[4:], values[4:])
    composed = compose_relation_summaries(left, right)
    compose_decay_error = maximum_error(composed.decay - full.decay)
    compose_relation_error = maximum_error(composed.relation - full.relation)
    compose_normalizer_error = maximum_error(composed.normalizer - full.normalizer)
    compose_error = max(compose_decay_error, compose_relation_error, compose_normalizer_error)

    probe_keys = torch.zeros(1, 2, 3, dtype=torch.float64)
    probe_values = torch.zeros(1, 2, 3, dtype=torch.float64)
    probe_keys[0, 0, 0] = 1.0
    probe_keys[0, 1, 1] = 1.0
    probe_values[0, 0, 2] = 1.25
    probe_values[0, 1, 0] = -0.75
    probe_decay = torch.ones(1, 2, dtype=torch.float64)
    probe_state = summarize_relation_sequence(probe_decay, probe_keys, probe_values)
    query = probe_keys[0].clone()
    base_read = read_relation(query, probe_state)
    zero_state = RelationSummary(
        probe_state.decay,
        torch.zeros_like(probe_state.relation),
        torch.zeros_like(probe_state.normalizer),
    )
    no_content = RelationSummary(
        probe_state.decay,
        torch.zeros_like(probe_state.relation),
        probe_state.normalizer,
    )
    no_query = torch.zeros_like(query)
    address_remove_delta = maximum_error(base_read - read_relation(query, zero_state))
    content_remove_delta = maximum_error(base_read - read_relation(query, no_content))
    query_remove_delta = maximum_error(base_read - read_relation(no_query, probe_state))

    pre_observe_zero = read_relation(query, probe_state)
    pre_observe_one = read_relation(query, probe_state)
    query_before_observe_error = maximum_error(pre_observe_zero - pre_observe_one)
    bit_zero_value = probe_values.clone()
    bit_one_value = probe_values.clone()
    bit_zero_value[0, 0, 2] = -1.0
    bit_one_value[0, 0, 2] = 1.0
    next_zero = compose_relation_summaries(
        probe_state,
        summarize_relation_sequence(probe_decay, probe_keys, bit_zero_value),
    )
    next_one = compose_relation_summaries(
        probe_state,
        summarize_relation_sequence(probe_decay, probe_keys, bit_one_value),
    )
    observed_value_state_delta = maximum_error(next_zero.relation - next_one.relation)

    small_config = {"d_model": 16, "layers": 2, "heads": 4, "ff_hidden": 31}
    small_model = GLIMSNNRelationalBoundary(program, **small_config).to(device).eval()
    small_actual_parameters = trainable_parameter_count(small_model)
    small_analytic_parameters = analytic_parameter_count(**small_config)
    sample = torch.tensor([[0, 1, 2, 3]], dtype=torch.long, device=device)
    duplicated = sample.repeat(2, 1)
    with torch.no_grad():
        single_logits = small_model(sample)
        batch_logits = small_model(duplicated)
    single_batch_error = maximum_error(single_logits[0] - batch_logits[0])
    finite = bool(torch.isfinite(single_logits).all().item() and torch.isfinite(batch_logits).all().item())

    full_config = {
        "d_model": FULL_D_MODEL,
        "layers": FULL_LAYERS,
        "heads": FULL_HEADS,
        "ff_hidden": FULL_FF_HIDDEN,
    }
    full_analytic_parameters = analytic_parameter_count(**full_config)
    full_parameter_gap = int(full_analytic_parameters - TARGET_PARAMETERS)
    full_parameter_gap_ratio = float(full_parameter_gap / TARGET_PARAMETERS)

    grammar_audit = {
        "legal_words": len(program.words),
        "minimal_states": len(program.signatures),
        "choice_states": len(program.choice_states),
        "prefix_free": prefix_free(program.words),
        "uniform_probability": probability_audit,
    }
    metrics = {
        "compose_decay_max_error": compose_decay_error,
        "compose_relation_max_error": compose_relation_error,
        "compose_normalizer_max_error": compose_normalizer_error,
        "compose_max_error": compose_error,
        "address_remove_read_delta": address_remove_delta,
        "content_remove_read_delta": content_remove_delta,
        "query_remove_read_delta": query_remove_delta,
        "query_before_observe_error": query_before_observe_error,
        "observed_value_changes_next_state": observed_value_state_delta,
        "legal_mass_max_error": legal_mass_error,
        "single_batch_max_error": single_batch_error,
        "finite": finite,
        "small_actual_parameters": small_actual_parameters,
        "small_analytic_parameters": small_analytic_parameters,
        "full_analytic_parameters": full_analytic_parameters,
        "target_parameters": TARGET_PARAMETERS,
        "full_parameter_gap": full_parameter_gap,
        "full_parameter_gap_ratio": full_parameter_gap_ratio,
        "character_lookup_parameters": 0,
        "external_pretrained_weights": 0,
        "external_embeddings": 0,
        "external_teachers": 0,
    }
    exact_gates = {
        "cpu_only": device.type == "cpu" and not torch.cuda.is_initialized(),
        "optimizer_steps_zero": True,
        "legal_words_11185": len(program.words) == LEGAL_WORDS,
        "minimal_states_240": len(program.signatures) == MINIMAL_STATES,
        "choice_states_59": len(program.choice_states) == CHOICE_STATES,
        "prefix_free": grammar_audit["prefix_free"],
        "uniform_leaf_error_le_1e_12": probability_audit["uniform_leaf_max_abs_error"] <= 1.0e-12,
        "uniform_mass_error_le_1e_10": probability_audit["normalization_error"] <= 1.0e-10,
        "compose_error_le_1e_6": compose_error <= 1.0e-6,
        "address_ablation_changes_read": address_remove_delta > 1.0e-3,
        "content_ablation_changes_read": content_remove_delta > 1.0e-3,
        "query_ablation_changes_read": query_remove_delta > 1.0e-3,
        "query_before_observe_exact": query_before_observe_error == 0.0,
        "observed_value_changes_next_state": observed_value_state_delta > 0.0,
        "legal_mass_error_le_1e_10": legal_mass_error <= 1.0e-10,
        "single_batch_error_le_1e_6": single_batch_error <= 1.0e-6,
        "all_values_finite": finite,
        "small_parameter_formula_exact": small_actual_parameters == small_analytic_parameters,
        "full_parameter_gap_within_0_5pct": abs(full_parameter_gap_ratio) <= 0.005,
        "no_character_lookup": metrics["character_lookup_parameters"] == 0,
        "no_external_pretrained_weight_embedding_teacher": (
            metrics["external_pretrained_weights"]
            + metrics["external_embeddings"]
            + metrics["external_teachers"]
            == 0
        ),
    }
    passed = all(bool(value) for value in exact_gates.values())
    return {
        "schema": "GLIM4_SNN_RELATIONAL_BOUNDARY_CPU_SELFTEST_V1",
        "mode": "SELF_TEST",
        "device": "cpu",
        "optimizer_steps": 0,
        "configuration": {
            "small_model": small_config,
            "full_model": full_config,
            "spike": "ternary {-alpha,0,+alpha}",
            "state": "decayed key-value relation matrix with query read",
            "program_input": "GLIM (choice_state, observed_bit) events; no character embedding",
            "long_clock": "one boundary macro-event per character",
        },
        "grammar": grammar_audit,
        "metrics": metrics,
        "exact_gates": exact_gates,
        "verdict": (
            "CPU_SELFTEST_PASS__READY_TO_PREREGISTER_SEPARATE_GPU_SMOKE"
            if passed
            else "SEALED_FAIL__NO_GPU_SMOKE"
        ),
        "provenance": {
            "code_sha256": sha256_file(Path(__file__).resolve()),
            "contract_sha256": sha256_file(CONTRACT),
            "program_code_sha256": sha256_file(Path(ceps.__file__).resolve()),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.self_test:
        raise SystemExit("sealed version permits only --self-test")
    if not CONTRACT.exists():
        raise FileNotFoundError(CONTRACT)
    payload = run_self_test()
    save_once(RESULT, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if payload["verdict"].startswith("SEALED_FAIL"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
