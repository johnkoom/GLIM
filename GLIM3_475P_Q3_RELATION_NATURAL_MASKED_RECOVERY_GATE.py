#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 475P: natural-replacement masked recovery trains a Q3 relation head."""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE as G460


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_475P_Q3관계_자연가림복원_직접관문_CARD.md"
OUTPUT = ROOT / "_glim3_475p_local" / "glim3_475p_results.json"
CODE_VERSION = "GLIM3_475P_Q3_RELATION_NATURAL_MASKED_RECOVERY_GATE_V1"
HELDOUT_WINDOWS = 32
MASK_SEED_MULTIPLIER = 17
MASK_EPOCH_MULTIPLIER = 29
Q3_COEFFICIENTS = (1, 2, 4, 8, 16, -32)


def _clamp_named(named_parameters) -> None:
    with torch.no_grad():
        for name, parameter in named_parameters:
            if name.endswith("gate_shadow"):
                parameter.clamp_(-4.0, 4.0)
            else:
                parameter.clamp_(-1.0, 1.0)


def _module_digest(module: nn.Module) -> str:
    return G437.tensor_digest(module.state_dict())


def _optimizer_digest(optimizer, parameters) -> str:
    digest = hashlib.sha256()
    for parameter in parameters:
        state = optimizer.state.get(parameter, {})
        for name in sorted(state):
            value = state[name]
            digest.update(name.encode("utf-8"))
            if torch.is_tensor(value):
                tensor = value.detach().contiguous().cpu()
                digest.update(str(tensor.dtype).encode("ascii"))
                digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
                digest.update(tensor.numpy().tobytes())
            else:
                digest.update(repr(value).encode("utf-8"))
    return digest.hexdigest()


class MaskedRecoveryGLIM(nn.Module):
    def __init__(self, core: Any, frame_table: torch.Tensor) -> None:
        super().__init__()
        self.core = core
        self.base = core.GLIMBitWordLM(frame_table, dim=G437.DIM, n_layers=2)
        self.relation = G460.Q3BitSliceMultiAttention(core, G437.DIM)

    def standard_logits(self, token_ids: torch.Tensor) -> torch.Tensor:
        states = self.base.encode_ids(token_ids)
        for layer in self.base.context_layers:
            states = layer(states, context_mode="full")
        return self.base.score_states(states)

    def first_states(self, token_ids: torch.Tensor) -> torch.Tensor:
        identity = self.base.encode_ids(token_ids)
        return self.base.context_layers[0](identity, context_mode="full")

    def frozen_context_logits(
        self, token_ids: torch.Tensor, target_positions: torch.Tensor
    ) -> torch.Tensor:
        first = self.first_states(token_ids)
        final = self.base.context_layers[1](first, context_mode="full")
        query_positions = target_positions - 1
        rows = torch.arange(token_ids.size(0), device=token_ids.device)
        return self.base.score_states(final[rows, query_positions])

    def masked_recovery(
        self,
        token_ids: torch.Tensor,
        target_positions: torch.Tensor,
        value_ownership_control: bool = False,
        return_parts: bool = False,
    ):
        first = self.first_states(token_ids)
        query, key, value = self.relation.q3_qkv(
            first, value_ownership_control
        )
        rows = torch.arange(token_ids.size(0), device=token_ids.device)
        query_positions = target_positions - 1
        selected_query = query[rows, :, query_positions, :]
        score = torch.matmul(
            selected_query.unsqueeze(-2), key.transpose(-2, -1)
        ).squeeze(-2) / math.sqrt(G437.HEAD_DIM)
        allowed = torch.ones_like(score, dtype=torch.bool)
        allowed[rows[:, None], torch.arange(G437.HEADS, device=score.device)[None, :], query_positions[:, None]] = False
        allowed[rows[:, None], torch.arange(G437.HEADS, device=score.device)[None, :], target_positions[:, None]] = False
        masked_score = score.masked_fill(~allowed, -1e4)
        attention = torch.softmax(masked_score.float(), dim=-1).to(score.dtype)
        mixed = torch.matmul(attention.unsqueeze(-2), value).squeeze(-2)
        mixed = mixed.reshape(token_ids.size(0), G437.RELATION_DIM)
        relation_word = self.relation.output(mixed)
        gate = self.core.importance_word(self.relation.gate_shadow) / 7.0
        selected_first = first[rows, query_positions]
        corrected = self.core.fixed_word(
            selected_first + 0.5 * gate * relation_word
        )
        middle = first.clone()
        middle[rows, query_positions] = corrected
        final = self.base.context_layers[1](middle, context_mode="full")
        logits = self.base.score_states(final[rows, query_positions])
        if not return_parts:
            return logits
        return logits, {
            "query": selected_query,
            "key": key,
            "value": value,
            "score": score,
            "attention": attention,
            "allowed": allowed,
            "relation_word": relation_word,
            "corrected": corrected,
            "query_positions": query_positions,
            "target_positions": target_positions,
        }


def make_natural_corruption(
    x: torch.Tensor,
    window_indices: np.ndarray,
    epoch: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    if x.size(0) < 2:
        raise G437.GateError("natural corruption needs at least two batch rows")
    partner = torch.roll(x, shifts=-1, dims=0)
    positions = torch.empty(x.size(0), dtype=torch.long, device=x.device)
    for row, window_index in enumerate(window_indices.tolist()):
        start = (
            int(window_index) * MASK_SEED_MULTIPLIER
            + int(epoch) * MASK_EPOCH_MULTIPLIER
        ) % (x.size(1) - 1) + 1
        chosen = None
        for offset in range(x.size(1) - 1):
            position = 1 + ((start - 1 + offset) % (x.size(1) - 1))
            if int(x[row, position]) != int(partner[row, position]):
                chosen = position
                break
        if chosen is None:
            raise G437.GateError("could not find a different natural replacement")
        positions[row] = chosen
    rows = torch.arange(x.size(0), device=x.device)
    corrupted = x.clone()
    targets = x[rows, positions].clone()
    replacements = partner[rows, positions].clone()
    corrupted[rows, positions] = replacements
    allowed = torch.zeros_like(x, dtype=torch.bool)
    allowed[rows, positions] = True
    mismatch = corrupted != x
    audit = {
        "changed_target_mismatches": int(torch.count_nonzero(
            corrupted[rows, positions] == x[rows, positions]
        )),
        "non_target_id_mismatches": int(torch.count_nonzero(mismatch & ~allowed)),
        "target_restore_mismatches": int(torch.count_nonzero(targets != x[rows, positions])),
        "replacement_nonpositive_ids": int(torch.count_nonzero(replacements <= 0)),
        "target_nonpositive_ids": int(torch.count_nonzero(targets <= 0)),
    }
    return corrupted, targets, positions, audit


def train_base(
    model: MaskedRecoveryGLIM,
    data: dict[str, Any],
    train_windows: int,
    seq_len: int,
    epochs: int,
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    parameters = list(model.base.parameters())
    named = list(model.base.named_parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=G437.LR, weight_decay=G437.WEIGHT_DECAY
    )
    order_rng = np.random.default_rng(G437.ORDER_SEED)
    history = []
    loss_hex = []
    steps = seen = 0
    model.train()
    for epoch in range(epochs):
        order = order_rng.permutation(train_windows)
        loss_sum = 0.0
        batches = 0
        for offset in range(0, len(order), G437.BATCH_SIZE):
            if time.perf_counter() - started > G437.DEADLINE_SECONDS:
                raise G437.GateError("deadline exceeded while training frozen base")
            chosen = order[offset : offset + G437.BATCH_SIZE]
            x, y = G437.pack(
                data["train_ids"], data["train_starts"][chosen], seq_len, device
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model.standard_logits(x)
            loss = F.cross_entropy(
                logits[..., 1:].reshape(-1, logits.size(-1) - 1),
                y.reshape(-1) - 1,
                label_smoothing=0.10,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            _clamp_named(named)
            loss_sum += float(loss.detach())
            loss_hex.append(float(loss.detach()).hex())
            batches += 1
            steps += 1
            seen += int(y.numel())
        history.append({
            "epoch": epoch + 1,
            "mean_standard_loss": loss_sum / max(batches, 1),
        })
    return {
        "steps": steps,
        "seen_next_tokens": seen,
        "loss_hex": loss_hex,
        "history": history,
        "parameter_digest": _module_digest(model.base),
        "optimizer_digest": _optimizer_digest(optimizer, parameters),
        "nonfinite_parameters": int(sum(
            torch.count_nonzero(~parameter.detach().isfinite()).item()
            for parameter in parameters
        )),
    }


def relation_signs(model: MaskedRecoveryGLIM) -> dict[str, torch.Tensor]:
    return {
        name: (getattr(model.relation, name).detach() >= 0).cpu()
        for name in ("query_shadow", "key_shadow", "value_shadow")
    }


def qk_signs(model: MaskedRecoveryGLIM) -> dict[str, torch.Tensor]:
    return {
        name: (getattr(model.relation, name).detach() >= 0).cpu()
        for name in ("query_shadow", "key_shadow")
    }


def train_recovery_arm(
    arm: str,
    model: MaskedRecoveryGLIM,
    data: dict[str, Any],
    train_windows: int,
    seq_len: int,
    epochs: int,
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    parameters = list(model.relation.parameters())
    named = list(model.relation.named_parameters())
    initial_sign = relation_signs(model)
    initial_qk_sign = qk_signs(model)
    optimizer = torch.optim.AdamW(
        parameters, lr=G437.LR, weight_decay=G437.WEIGHT_DECAY
    )
    order_rng = np.random.default_rng(G437.ORDER_SEED)
    history = []
    loss_hex = []
    steps = examples = 0
    finite_gradient_steps = nonzero_gradient_steps = 0
    qk_finite_gradient_steps = qk_nonzero_gradient_steps = 0
    gradient_norm_sum = 0.0
    qk_gradient_norm_sum = 0.0
    audit_totals = {
        "changed_target_mismatches": 0,
        "non_target_id_mismatches": 0,
        "target_restore_mismatches": 0,
        "replacement_nonpositive_ids": 0,
        "target_nonpositive_ids": 0,
        "target_roll_restore_mismatches": 0,
        "target_roll_positive_count_error": 0,
        "target_roll_multiset_mismatches": 0,
    }
    position_counts = torch.zeros(seq_len, dtype=torch.int64)
    model.train()
    for epoch in range(epochs):
        order = order_rng.permutation(train_windows)
        loss_sum = 0.0
        batches = 0
        for offset in range(0, len(order), G437.BATCH_SIZE):
            if time.perf_counter() - started > G437.DEADLINE_SECONDS:
                raise G437.GateError(f"deadline exceeded while training {arm}")
            chosen = order[offset : offset + G437.BATCH_SIZE]
            x, _ = G437.pack(
                data["train_ids"], data["train_starts"][chosen], seq_len, device
            )
            corrupted, native_targets, positions, audit = make_natural_corruption(
                x, chosen, epoch
            )
            rolled_targets = torch.roll(native_targets, shifts=1, dims=0)
            restored = torch.roll(rolled_targets, shifts=-1, dims=0)
            targets = native_targets if arm == "main" else rolled_targets
            optimizer.zero_grad(set_to_none=True)
            logits = model.masked_recovery(corrupted, positions, False)
            loss = F.cross_entropy(logits[:, 1:], targets - 1)
            loss.backward()
            finite = True
            squared = 0.0
            nonzero = 0
            for parameter in parameters:
                if parameter.grad is None:
                    continue
                finite = finite and bool(torch.isfinite(parameter.grad).all())
                squared += float((parameter.grad.detach() ** 2).sum())
                nonzero += int(torch.count_nonzero(parameter.grad))
            gradient_norm = math.sqrt(squared)
            qk_gradients = [
                model.relation.query_shadow.grad,
                model.relation.key_shadow.grad,
            ]
            qk_finite = all(
                gradient is not None and bool(torch.isfinite(gradient).all())
                for gradient in qk_gradients
            )
            qk_squared = sum(
                float((gradient.detach() ** 2).sum())
                for gradient in qk_gradients if gradient is not None
            )
            qk_nonzero = sum(
                int(torch.count_nonzero(gradient))
                for gradient in qk_gradients if gradient is not None
            )
            finite_gradient_steps += int(finite)
            nonzero_gradient_steps += int(nonzero > 0)
            qk_finite_gradient_steps += int(qk_finite)
            qk_nonzero_gradient_steps += int(qk_nonzero > 0)
            gradient_norm_sum += gradient_norm
            qk_gradient_norm_sum += math.sqrt(qk_squared)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            _clamp_named(named)
            loss_sum += float(loss.detach())
            loss_hex.append(float(loss.detach()).hex())
            batches += 1
            steps += 1
            examples += int(targets.numel())
            position_counts += torch.bincount(
                positions.detach().cpu(), minlength=seq_len
            )
            for key, value in audit.items():
                audit_totals[key] += int(value)
            audit_totals["target_roll_restore_mismatches"] += int(
                torch.count_nonzero(restored != native_targets)
            )
            audit_totals["target_roll_positive_count_error"] += abs(
                int(torch.count_nonzero(rolled_targets > 0))
                - int(torch.count_nonzero(native_targets > 0))
            )
            audit_totals["target_roll_multiset_mismatches"] += int(
                torch.count_nonzero(
                    torch.sort(rolled_targets).values
                    != torch.sort(native_targets).values
                )
            )
        history.append({
            "epoch": epoch + 1,
            "mean_recovery_loss": loss_sum / max(batches, 1),
        })
    final_sign = relation_signs(model)
    final_qk_sign = qk_signs(model)
    sign_flip = float(torch.stack([
        (final_sign[name] != initial_sign[name]).float().mean()
        for name in initial_sign
    ]).mean())
    qk_sign_flip = float(torch.stack([
        (final_qk_sign[name] != initial_qk_sign[name]).float().mean()
        for name in initial_qk_sign
    ]).mean())
    return {
        "steps": steps,
        "recovery_examples": examples,
        "objective_reads": examples,
        "loss_hex": loss_hex,
        "history": history,
        "finite_gradient_steps": finite_gradient_steps,
        "nonzero_gradient_steps": nonzero_gradient_steps,
        "gradient_norm_mean": gradient_norm_sum / max(steps, 1),
        "qk_finite_gradient_steps": qk_finite_gradient_steps,
        "qk_nonzero_gradient_steps": qk_nonzero_gradient_steps,
        "qk_gradient_norm_mean": qk_gradient_norm_sum / max(steps, 1),
        "relation_sign_flip_fraction": sign_flip,
        "qk_sign_flip_fraction": qk_sign_flip,
        "parameter_digest": _module_digest(model.relation),
        "optimizer_digest": _optimizer_digest(optimizer, parameters),
        "nonfinite_parameters": int(sum(
            torch.count_nonzero(~parameter.detach().isfinite()).item()
            for parameter in parameters
        )),
        "mask_position_counts": [int(value) for value in position_counts.tolist()],
        "unique_mask_positions": int(torch.count_nonzero(position_counts)),
        **audit_totals,
    }


def _int6_bits(word: torch.Tensor):
    integer = torch.round(word * 8.0).to(torch.int64)
    unsigned = integer & 63
    bits = torch.stack([(unsigned >> shift) & 1 for shift in range(6)], dim=-1)
    return integer, bits


@torch.no_grad()
def q3_xnor_audit(
    model: MaskedRecoveryGLIM,
    corrupted: torch.Tensor,
    positions: torch.Tensor,
) -> dict[str, Any]:
    _, parts = model.masked_recovery(
        corrupted[:2], positions[:2], False, return_parts=True
    )
    query = parts["query"]
    key = parts["key"]
    value = parts["value"]
    query_integer, query_bits = _int6_bits(query)
    key_integer, key_bits = _int6_bits(key)
    direct = (query_integer.unsqueeze(-2) * key_integer).sum(-1)
    weighted_matches = torch.zeros_like(direct)
    for q_plane, q_coefficient in enumerate(Q3_COEFFICIENTS):
        q_bits = query_bits[..., q_plane].unsqueeze(-2)
        for k_plane, k_coefficient in enumerate(Q3_COEFFICIENTS):
            k_bits = key_bits[..., k_plane]
            matches = (q_bits == k_bits).sum(-1).to(torch.int64)
            weighted_matches.add_(q_coefficient * k_coefficient * matches)
    query_sum = query_integer.sum(-1).unsqueeze(-1)
    key_sum = key_integer.sum(-1)
    rebuilt = (
        weighted_matches - G437.HEAD_DIM - query_sum - key_sum
    ) // 2
    rows = torch.arange(parts["attention"].size(0), device=corrupted.device)
    heads = torch.arange(G437.HEADS, device=corrupted.device)
    forbidden_mass = (
        parts["attention"][rows[:, None], heads[None, :], parts["query_positions"][:, None]].abs().sum()
        + parts["attention"][rows[:, None], heads[None, :], parts["target_positions"][:, None]].abs().sum()
    )
    q3_mismatches = sum(
        int(torch.count_nonzero(tensor != model.core.fixed_word(tensor)))
        for tensor in (query, key, value, parts["relation_word"], parts["corrected"])
    )
    return {
        "q3_dot_xnor_mismatches": int(torch.count_nonzero(direct != rebuilt)),
        "qkv_relation_q3_mismatches": q3_mismatches,
        "forbidden_attention_mass": float(forbidden_mass),
        "attention_row_sum_max_error": float(
            (parts["attention"].sum(-1) - 1.0).abs().max()
        ),
        "nonfinite_values": int(
            torch.count_nonzero(~parts["attention"].isfinite())
            + torch.count_nonzero(~parts["score"].isfinite())
        ),
        "tested_scores": int(direct.numel()),
        "xnor_plane_pairs_per_score": 36,
    }


def _window_comparison(main: np.ndarray, other: np.ndarray) -> dict[str, float]:
    difference = main - other
    wins = float(np.mean(difference < 0))
    losses = float(np.mean(difference > 0))
    return {
        "mean_bpc_difference": float(difference.mean()),
        "bpc_improvement": float(-difference.mean()),
        "window_win_fraction": wins,
        "window_loss_fraction": losses,
        "window_net_win_percentage_points": 100.0 * (wins - losses),
    }


@torch.no_grad()
def evaluate_direct(
    main: MaskedRecoveryGLIM,
    control: MaskedRecoveryGLIM,
    data: dict[str, Any],
    seq_len: int,
    device: torch.device,
    started: float,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    starts = np.asarray(data["val_starts"][:HELDOUT_WINDOWS], dtype=np.int64)
    nll = {name: [] for name in ("main", "control", "anchor", "value_roll")}
    accuracy = {name: [] for name in nll}
    top_source_main: list[torch.Tensor] = []
    top_source_control: list[torch.Tensor] = []
    mask_positions: list[torch.Tensor] = []
    corruption_audit = {
        "changed_target_mismatches": 0,
        "non_target_id_mismatches": 0,
        "target_restore_mismatches": 0,
        "replacement_nonpositive_ids": 0,
        "target_nonpositive_ids": 0,
    }
    audit_batch = None
    for offset in range(0, len(starts), G437.BATCH_SIZE):
        if time.perf_counter() - started > G437.DEADLINE_SECONDS:
            raise G437.GateError("deadline exceeded in masked recovery evaluation")
        chosen = starts[offset : offset + G437.BATCH_SIZE]
        x, _ = G437.pack(data["val_ids"], chosen, seq_len, device)
        corrupted, targets, positions, audit = make_natural_corruption(
            x, chosen, 0
        )
        main_logits, main_parts = main.masked_recovery(
            corrupted, positions, False, return_parts=True
        )
        control_logits, control_parts = control.masked_recovery(
            corrupted, positions, False, return_parts=True
        )
        value_roll_logits = main.masked_recovery(corrupted, positions, True)
        anchor_logits = main.frozen_context_logits(corrupted, positions)
        for name, logits in (
            ("main", main_logits),
            ("control", control_logits),
            ("anchor", anchor_logits),
            ("value_roll", value_roll_logits),
        ):
            losses = F.cross_entropy(logits, targets, reduction="none") / math.log(2.0)
            nll[name].append(losses.cpu().numpy())
            accuracy[name].append((logits.argmax(-1) == targets).float().cpu().numpy())
        top_source_main.append(main_parts["attention"].mean(1).argmax(-1).cpu())
        top_source_control.append(control_parts["attention"].mean(1).argmax(-1).cpu())
        mask_positions.append(positions.cpu())
        for key, value in audit.items():
            corruption_audit[key] += int(value)
        if audit_batch is None:
            audit_batch = (corrupted.detach(), positions.detach())

    merged_nll = {name: np.concatenate(values).astype(np.float64) for name, values in nll.items()}
    merged_accuracy = {name: np.concatenate(values).astype(np.float64) for name, values in accuracy.items()}
    main_top = torch.cat(top_source_main)
    control_top = torch.cat(top_source_control)
    positions_all = torch.cat(mask_positions)
    source_counts = torch.bincount(main_top, minlength=seq_len)
    mask_counts = torch.bincount(positions_all, minlength=seq_len)
    comparisons = {
        other: _window_comparison(merged_nll["main"], merged_nll[other])
        for other in ("control", "anchor", "value_roll")
    }
    arms = {
        name: {
            "bpc": float(merged_nll[name].mean()),
            "accuracy": float(merged_accuracy[name].mean()),
        }
        for name in merged_nll
    }
    xnor = q3_xnor_audit(main, audit_batch[0], audit_batch[1])
    result = {
        "heldout_windows": HELDOUT_WINDOWS,
        "arms": arms,
        "comparisons": comparisons,
        "main_control_top_source_difference_fraction": float(
            (main_top != control_top).float().mean()
        ),
        "unique_main_top_sources": int(torch.count_nonzero(source_counts)),
        "maximum_main_top_source_share": float(
            source_counts.max().float() / max(len(main_top), 1)
        ),
        "main_top_source_counts": [int(value) for value in source_counts.tolist()],
        "unique_mask_positions": int(torch.count_nonzero(mask_counts)),
        "maximum_mask_position_share": float(
            mask_counts.max().float() / max(len(positions_all), 1)
        ),
        "mask_position_counts": [int(value) for value in mask_counts.tolist()],
        "top_source_equals_query_or_target": int(torch.count_nonzero(
            (main_top == positions_all) | (main_top == positions_all - 1)
        )),
        **corruption_audit,
    }
    return result, xnor, {
        "heldout_starts": [int(value) for value in starts.tolist()],
        "heldout_starts_sha256": hashlib.sha256(starts.tobytes()).hexdigest(),
    }


def direct_gate(
    data_audit: dict[str, Any],
    base_training: dict[str, Any],
    main_training: dict[str, Any],
    control_training: dict[str, Any],
    model_audit: dict[str, Any],
    xnor: dict[str, Any],
    evaluation: dict[str, Any],
    elapsed: float,
) -> tuple[bool, list[str]]:
    arms = evaluation["arms"]
    comparisons = evaluation["comparisons"]
    checks = {
        "no_oov": data_audit["train_oov"] == 0 and data_audit["validation_oov"] == 0,
        "train_heldout_disjoint": data_audit["train_validation_overlap"] == 0,
        "base_training_finite": base_training["nonfinite_parameters"] == 0,
        "base_frozen_exact": model_audit["base_main_control_digest_equal"] and model_audit["base_digest_preserved"],
        "base_has_no_trainable_parameters": model_audit["base_trainable_parameters_after_freeze"] == 0,
        "relation_initial_exact": model_audit["relation_initial_digest_equal"],
        "relation_training_changes_ownership": model_audit["relation_main_control_parameter_difference_fraction"] >= 0.20,
        "natural_corruption_exact": (
            evaluation["changed_target_mismatches"] == 0
            and evaluation["non_target_id_mismatches"] == 0
            and evaluation["target_restore_mismatches"] == 0
            and evaluation["replacement_nonpositive_ids"] == 0
            and evaluation["target_nonpositive_ids"] == 0
        ),
        "training_corruption_exact": all(
            training["changed_target_mismatches"] == 0
            and training["non_target_id_mismatches"] == 0
            and training["target_restore_mismatches"] == 0
            and training["replacement_nonpositive_ids"] == 0
            and training["target_nonpositive_ids"] == 0
            for training in (main_training, control_training)
        ),
        "target_roll_exact": (
            control_training["target_roll_restore_mismatches"] == 0
            and control_training["target_roll_positive_count_error"] == 0
            and control_training["target_roll_multiset_mismatches"] == 0
        ),
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "q3_values_exact": xnor["qkv_relation_q3_mismatches"] == 0,
        "forbidden_attention_zero": xnor["forbidden_attention_mass"] == 0,
        "attention_rows_normalized": xnor["attention_row_sum_max_error"] <= 1e-6,
        "finite_attention": xnor["nonfinite_values"] == 0,
        "main_gradients_finite_nonzero": (
            main_training["finite_gradient_steps"] == main_training["steps"]
            and main_training["nonzero_gradient_steps"] == main_training["steps"]
            and main_training["gradient_norm_mean"] > 0
        ),
        "main_qk_gradients_finite_nonzero": (
            main_training["qk_finite_gradient_steps"] == main_training["steps"]
            and main_training["qk_nonzero_gradient_steps"] == main_training["steps"]
            and main_training["qk_gradient_norm_mean"] > 0
        ),
        "control_gradients_finite_nonzero": (
            control_training["finite_gradient_steps"] == control_training["steps"]
            and control_training["nonzero_gradient_steps"] == control_training["steps"]
            and control_training["gradient_norm_mean"] > 0
        ),
        "control_qk_gradients_finite_nonzero": (
            control_training["qk_finite_gradient_steps"] == control_training["steps"]
            and control_training["qk_nonzero_gradient_steps"] == control_training["steps"]
            and control_training["qk_gradient_norm_mean"] > 0
        ),
        "qkv_signs_change": (
            main_training["relation_sign_flip_fraction"] > 0
            and control_training["relation_sign_flip_fraction"] > 0
        ),
        "qk_signs_change": (
            main_training["qk_sign_flip_fraction"] > 0
            and control_training["qk_sign_flip_fraction"] > 0
        ),
        "registered_training_budget_exact": (
            main_training["steps"] == 128
            and control_training["steps"] == 128
            and main_training["recovery_examples"] == 2048
            and control_training["recovery_examples"] == 2048
        ),
        "finite_relation_parameters": main_training["nonfinite_parameters"] == 0 and control_training["nonfinite_parameters"] == 0,
        "mask_positions_diverse": evaluation["unique_mask_positions"] >= 8 and evaluation["maximum_mask_position_share"] <= 0.50,
        "source_positions_diverse": evaluation["unique_main_top_sources"] >= 8 and evaluation["maximum_main_top_source_share"] <= 0.50,
        "forbidden_not_selected": evaluation["top_source_equals_query_or_target"] == 0,
        "ownership_changes_attention": evaluation["main_control_top_source_difference_fraction"] >= 0.20,
        "main_beats_target_control_bpc": comparisons["control"]["bpc_improvement"] >= 0.10,
        "main_beats_frozen_context_bpc": comparisons["anchor"]["bpc_improvement"] >= 0.02,
        "main_beats_value_roll_bpc": comparisons["value_roll"]["bpc_improvement"] >= 0.05,
        "main_accuracy_noninferior": all(
            arms["main"]["accuracy"] >= arms[other]["accuracy"]
            for other in ("control", "anchor", "value_roll")
        ),
        "main_window_net_wins": all(
            comparisons[other]["window_net_win_percentage_points"] >= 20.0
            for other in ("control", "anchor", "value_roll")
        ),
        "within_deadline": elapsed <= G437.DEADLINE_SECONDS,
    }
    failures = [name for name, passed in checks.items() if not bool(passed)]
    return not failures, failures


def run(self_test: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise G437.GateError("475P requires CUDA")
    if G437.sha256_file(G437.CHECKPOINT) != G437.EXPECTED_CHECKPOINT:
        raise G437.GateError("checkpoint hash mismatch")
    if not G437.CORPUS.exists():
        raise G437.GateError(f"missing corpus: {G437.CORPUS}")
    device = torch.device("cuda")
    core = G437.import_file(G437.CORE_PATH, "glim3_475_core")
    core.DEVICE = device
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    payload = torch.load(
        G437.CHECKPOINT, map_location="cpu", weights_only=False, mmap=True
    )
    char2idx = payload["char2idx"]
    idx2char = {index: char for char, index in char2idx.items()}
    frame_table = core.build_frame_table(idx2char)
    if frame_table.shape != (2561, 58):
        raise G437.GateError(f"unexpected frame table: {tuple(frame_table.shape)}")

    train_windows = 4 if self_test else G437.TRAIN_WINDOWS
    heldout_windows = 4 if self_test else HELDOUT_WINDOWS
    seq_len = 8 if self_test else G437.SEQ_LEN
    base_epochs = 1 if self_test else G437.EPOCHS
    recovery_epochs = 1 if self_test else G437.EPOCHS
    data = G437.load_data(char2idx, train_windows, heldout_windows, seq_len)
    if data["audit"]["train_oov"] or data["audit"]["validation_oov"]:
        raise G437.GateError("OOV in registered data")

    torch.manual_seed(G437.INIT_SEED)
    torch.cuda.manual_seed_all(G437.INIT_SEED)
    template = MaskedRecoveryGLIM(core, frame_table).to(device)
    initial_relation_state = copy.deepcopy(template.relation.state_dict())
    initial_relation_digest = G437.tensor_digest(initial_relation_state)
    base_training = train_base(
        template, data, train_windows, seq_len, base_epochs, device, started
    )
    frozen_base_state = copy.deepcopy(template.base.state_dict())
    frozen_base_digest = G437.tensor_digest(frozen_base_state)

    def make_arm() -> MaskedRecoveryGLIM:
        torch.manual_seed(G437.INIT_SEED)
        torch.cuda.manual_seed_all(G437.INIT_SEED)
        model = MaskedRecoveryGLIM(core, frame_table).to(device)
        model.base.load_state_dict(frozen_base_state, strict=True)
        model.relation.load_state_dict(initial_relation_state, strict=True)
        for parameter in model.base.parameters():
            parameter.requires_grad_(False)
        return model

    main = make_arm()
    control = make_arm()
    initial_equal = (
        _module_digest(main.relation) == initial_relation_digest
        and _module_digest(control.relation) == initial_relation_digest
    )
    main_training = train_recovery_arm(
        "main", main, data, train_windows, seq_len, recovery_epochs, device, started
    )
    control_training = train_recovery_arm(
        "control", control, data, train_windows, seq_len, recovery_epochs, device, started
    )

    if self_test:
        x, _ = G437.pack(
            data["val_ids"], data["val_starts"][:heldout_windows], seq_len, device
        )
        corrupted, targets, positions, corruption = make_natural_corruption(
            x, np.asarray(data["val_starts"][:heldout_windows]), 0
        )
        logits, parts = main.masked_recovery(
            corrupted, positions, False, return_parts=True
        )
        xnor = q3_xnor_audit(main, corrupted, positions)
        result = {
            "verdict": "GLIM3_475P_SELF_TEST_PASS",
            "code_version": CODE_VERSION,
            "shape": list(logits.shape),
            "target_shape": list(targets.shape),
            "attention_shape": list(parts["attention"].shape),
            "corruption": corruption,
            "base_training": base_training,
            "main_training": main_training,
            "control_training": control_training,
            "xnor": xnor,
            "elapsed_seconds": time.perf_counter() - started,
        }
        if (
            result["shape"] != [heldout_windows, 2561]
            or result["target_shape"] != [heldout_windows]
            or xnor["q3_dot_xnor_mismatches"] != 0
            or xnor["qkv_relation_q3_mismatches"] != 0
            or xnor["forbidden_attention_mass"] != 0
            or any(corruption.values())
        ):
            raise G437.GateError("475P self-test failed")
        G437.atomic_json(OUTPUT.with_name("glim3_475p_self_test.json"), result)
        return result

    evaluation, xnor, heldout_receipt = evaluate_direct(
        main, control, data, seq_len, device, started
    )
    main_relation_vector = torch.cat([
        value.detach().reshape(-1).cpu() for value in main.relation.parameters()
    ])
    control_relation_vector = torch.cat([
        value.detach().reshape(-1).cpu() for value in control.relation.parameters()
    ])
    model_audit = {
        "base_main_control_digest_equal": _module_digest(main.base) == _module_digest(control.base),
        "base_digest_preserved": _module_digest(main.base) == frozen_base_digest and _module_digest(control.base) == frozen_base_digest,
        "relation_initial_digest_equal": initial_equal,
        "relation_main_control_parameter_difference_fraction": float(
            (main_relation_vector != control_relation_vector).float().mean()
        ),
        "base_trainable_parameters_after_freeze": int(sum(
            parameter.numel() for parameter in main.base.parameters() if parameter.requires_grad
        )) + int(sum(
            parameter.numel() for parameter in control.base.parameters() if parameter.requires_grad
        )),
    }
    elapsed = time.perf_counter() - started
    passed, failures = direct_gate(
        data["audit"], base_training, main_training, control_training,
        model_audit, xnor, evaluation, elapsed
    )
    result = {
        "verdict": (
            "GLIM3_475P_DIRECT_PASS_NATURAL_MASKED_RECOVERY_NEEDS_QUALITY_INTEGRATION"
            if passed
            else "GLIM3_475P_DIRECT_FAIL_CLOSE_NATURAL_MASKED_RECOVERY_RELATION"
        ),
        "code_version": CODE_VERSION,
        "configuration": {
            "dim": G437.DIM,
            "glim_layers": 2,
            "heads": G437.HEADS,
            "head_dim": G437.HEAD_DIM,
            "sequence_length": seq_len,
            "train_windows": train_windows,
            "heldout_windows": heldout_windows,
            "base_epochs": base_epochs,
            "recovery_epochs": recovery_epochs,
            "batch_size": G437.BATCH_SIZE,
            "learning_rate": G437.LR,
            "weight_decay": G437.WEIGHT_DECAY,
            "natural_replacement_only": True,
            "mask_oov_or_zero_frame": False,
            "query_position": "target_position_minus_one",
            "query_and_corrupted_target_excluded_from_attention": True,
            "qkv_q3": True,
            "qk_exact_xnor_plane_pairs": 36,
            "attention_float_softmax": True,
            "human_semantic_labels": False,
            "external_models_weights_embeddings": False,
            "quality_bpc_calls": 0,
            "generation_calls": 0,
        },
        "data": {**data["audit"], **heldout_receipt},
        "base_training": base_training,
        "main_training": main_training,
        "control_training": control_training,
        "model_audit": model_audit,
        "xnor": xnor,
        "evaluation": evaluation,
        "direct_gate_pass": passed,
        "direct_gate_failures": failures,
        "resource": {
            "elapsed_seconds": elapsed,
            "deadline_seconds": G437.DEADLINE_SECONDS,
            "within_deadline": elapsed <= G437.DEADLINE_SECONDS,
            "unique_base_next_tokens": train_windows * seq_len,
            "registered_recovery_target_events_per_arm": train_windows * recovery_epochs,
            "recovery_objective_reads_total": main_training["objective_reads"] + control_training["objective_reads"],
            "recovery_input_token_positions_total": (
                main_training["recovery_examples"] + control_training["recovery_examples"]
            ) * seq_len,
            "gpu_name": torch.cuda.get_device_name(device),
        },
        "asset_hashes": {
            "checkpoint": G437.sha256_file(G437.CHECKPOINT),
            "core": G437.sha256_file(G437.CORE_PATH),
            "code": G437.sha256_file(Path(__file__)),
            "card": G437.sha256_file(CARD),
        },
        "claim_boundary": (
            "direct-only natural-replacement masked recovery by a Q3 relation head over a "
            "frozen same-origin dim64 GLIM; not next-token quality, human meaning, syntax, "
            "causality, fully-binary softmax, official 58/66/38, or packed speed"
        ),
    }
    G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if args.self_test:
        print(result["verdict"])
    elif result["direct_gate_pass"]:
        print("자연가림복원 직접관문 통과 — 476P 품질통합 자격")
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
