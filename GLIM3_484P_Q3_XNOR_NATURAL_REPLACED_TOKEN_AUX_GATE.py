#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 484P: generator-free natural replaced-token Q3/XNOR auxiliary learning."""

from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_484P_Q3_XNOR_자연치환탐지_보조학습_CARD.md"
OUTPUT = ROOT / "_glim3_484p_local" / "glim3_484p_results.json"
CODE_VERSION = "GLIM3_484P_Q3_XNOR_NATURAL_REPLACED_TOKEN_AUX_GATE_V1"

BLOCK = 8
HEADS = 2
HEAD_DIM = 16
RELATION_DIM = HEADS * HEAD_DIM
COEFFICIENTS = (1, 2, 4, 8, 16, -32)


class Q3NaturalReplacementDetector(nn.Module):
    def __init__(self, core: Any, dim: int) -> None:
        super().__init__()
        self.core = core
        self.dim = dim
        bound = 1.0 / math.sqrt(dim)
        self.query_shadow = nn.Parameter(torch.empty(RELATION_DIM, dim))
        self.key_shadow = nn.Parameter(torch.empty(RELATION_DIM, dim))
        self.value_shadow = nn.Parameter(torch.empty(RELATION_DIM, dim))
        nn.init.uniform_(self.query_shadow, -bound, bound)
        nn.init.uniform_(self.key_shadow, -bound, bound)
        nn.init.uniform_(self.value_shadow, -bound, bound)
        self.classifier = core.BitSliceLinear(RELATION_DIM, 1)

    def _project(self, states: torch.Tensor, shadow: torch.Tensor) -> torch.Tensor:
        weights = self.core.hard_sign(shadow)
        projected = F.linear(self.core.fixed_word(states), weights)
        projected = projected / self.core.power_of_two_divisor(self.dim)
        word = self.core.fixed_word(projected)
        return word.view(states.size(0), states.size(1), HEADS, HEAD_DIM).transpose(1, 2)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch, length, _ = states.shape
        query = self._project(states, self.query_shadow)
        key = self._project(states, self.key_shadow)
        value = self._project(states, self.value_shadow)
        score = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(HEAD_DIM)
        self_mask = torch.eye(length, dtype=torch.bool, device=states.device)
        attention = torch.softmax(
            score.masked_fill(self_mask.view(1, 1, length, length), -1e4).float(), dim=-1
        ).to(score.dtype)
        mixed = torch.matmul(attention, value).transpose(1, 2).reshape(batch, length, RELATION_DIM)
        query_word = query.transpose(1, 2).reshape(batch, length, RELATION_DIM)
        agreement = self.core.fixed_word(query_word * mixed / 4.0)
        logits = self.classifier(agreement).squeeze(-1)
        return logits, {
            "query": query,
            "key": key,
            "value": value,
            "score": score,
            "attention": attention,
            "agreement": agreement,
            "finite": torch.isfinite(logits).all() & torch.isfinite(attention).all(),
        }


class ReplacementAuxGLIM(nn.Module):
    def __init__(self, core: Any, frame_table: torch.Tensor) -> None:
        super().__init__()
        self.core = core
        self.base = core.GLIMBitWordLM(frame_table, dim=G437.DIM, n_layers=2)
        self.detector = Q3NaturalReplacementDetector(core, G437.DIM)

    def standard_internal(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        state = self.base.encode_ids(token_ids)
        first = self.base.context_layers[0](state, context_mode="full")
        final = self.base.context_layers[1](first, context_mode="full")
        return self.base.score_states(final), first, final

    def standard_logits(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.standard_internal(token_ids)[0]

    def replacement_logits(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        state = self.base.encode_ids(token_ids)
        first = self.base.context_layers[0](state, context_mode="full")
        return self.detector(first)

    def forward(
        self,
        token_ids: torch.Tensor,
        relation_enabled: bool = False,
        value_ownership_control: bool = False,
        return_internal: bool = False,
    ) -> Any:
        logits, first, final = self.standard_internal(token_ids)
        if not return_internal:
            return logits
        diagnostics = {
            "relation": None,
            "relation_word": torch.zeros_like(first),
            "gate": torch.zeros(1, device=first.device),
            "selected_fraction": torch.zeros((), device=first.device),
            "mid_state_change": torch.zeros((), device=first.device),
            "finite": torch.isfinite(final).all(),
        }
        return logits, first, first, final, diagnostics


def detector_signs(model: ReplacementAuxGLIM) -> dict[str, torch.Tensor]:
    return {
        name: (getattr(model.detector, name).detach() >= 0).cpu()
        for name in ("query_shadow", "key_shadow", "value_shadow")
    }


def clamp_latents(model: nn.Module) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.clamp_(-1.0, 1.0)


def make_natural_replacements(
    x: torch.Tensor,
    window_indices: np.ndarray,
    epoch: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    batch, length = x.shape
    if length % BLOCK:
        raise G437.GateError("replacement sequence length must be divisible by block")
    if batch < 2:
        raise G437.GateError("replacement needs at least two batch rows")
    blocks = length // BLOCK
    positive = torch.empty((batch, blocks), dtype=torch.long, device=x.device)
    negative = torch.empty_like(positive)
    corrupted = x.clone()
    donor_nonpositive = changed_failures = 0
    for row in range(batch):
        window_index = int(window_indices[row])
        for block in range(blocks):
            local = (window_index * 17 + epoch * 5 + block * 3) % BLOCK
            position = block * BLOCK + local
            chosen = None
            for shift in range(1, batch):
                donor_row = (row + shift) % batch
                if int(x[donor_row, position]) != int(x[row, position]):
                    chosen = donor_row
                    break
            if chosen is None:
                raise G437.GateError("no different natural donor in batch")
            donor = x[chosen, position]
            donor_nonpositive += int(donor <= 0)
            corrupted[row, position] = donor
            changed_failures += int(corrupted[row, position] == x[row, position])
            positive[row, block] = position
            negative[row, block] = block * BLOCK + ((local + BLOCK // 2) % BLOCK)
    changed = corrupted != x
    allowed = torch.zeros_like(changed)
    allowed.scatter_(1, positive, True)
    audit = {
        "changed_target_mismatches": changed_failures,
        "nonreplacement_id_mismatches": int(torch.count_nonzero(changed & ~allowed)),
        "replacement_count_error": abs(int(torch.count_nonzero(changed)) - batch * blocks),
        "donor_nonpositive_ids": donor_nonpositive,
        "source_nonpositive_ids": int(torch.count_nonzero(x.gather(1, positive) <= 0)),
        "positive_negative_position_collisions": int(torch.count_nonzero(positive == negative)),
    }
    return corrupted, positive, negative, audit


def selected_detection_loss(
    logits: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pos = logits.gather(1, positive)
    neg = logits.gather(1, negative)
    selected = torch.cat((pos, neg), dim=1)
    targets = torch.cat((torch.ones_like(pos), torch.zeros_like(neg)), dim=1)
    return F.binary_cross_entropy_with_logits(selected, targets), selected, targets


def make_model(
    core: Any,
    frame_table: torch.Tensor,
    initial_state: dict[str, torch.Tensor],
    device: torch.device,
) -> ReplacementAuxGLIM:
    torch.manual_seed(G437.INIT_SEED)
    torch.cuda.manual_seed_all(G437.INIT_SEED)
    model = ReplacementAuxGLIM(core, frame_table).to(device)
    model.load_state_dict(initial_state, strict=True)
    return model


def train_arm(
    arm: str,
    model: ReplacementAuxGLIM,
    data: dict[str, Any],
    seq_len: int,
    epochs: int,
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    initial_vector = torch.cat([value.detach().reshape(-1).cpu() for value in model.parameters()])
    initial_signs = detector_signs(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=G437.LR, weight_decay=G437.WEIGHT_DECAY)
    order_rng = np.random.default_rng(G437.ORDER_SEED)
    base_parameters = list(model.base.parameters())
    detector_parameters = list(model.detector.parameters())
    history: list[dict[str, float]] = []
    steps = seen = 0
    aux_body_finite = aux_body_nonzero = detector_finite = detector_nonzero = 0
    audit_totals = {
        "changed_target_mismatches": 0,
        "nonreplacement_id_mismatches": 0,
        "replacement_count_error": 0,
        "donor_nonpositive_ids": 0,
        "source_nonpositive_ids": 0,
        "positive_negative_position_collisions": 0,
        "control_roll_restore_mismatches": 0,
        "control_position_multiset_mismatches": 0,
        "control_positive_count_error": 0,
    }
    model.train()
    for epoch in range(epochs):
        order = order_rng.permutation(len(data["train_starts"]))
        language_sum = detector_sum = 0.0
        batches = 0
        for offset in range(0, len(order), G437.BATCH_SIZE):
            if time.perf_counter() - started > G437.DEADLINE_SECONDS:
                raise G437.GateError(f"deadline exceeded in 484P {arm}")
            chosen = order[offset : offset + G437.BATCH_SIZE]
            x, y = G437.pack(data["train_ids"], data["train_starts"][chosen], seq_len, device)
            corrupted, native_pos, native_neg, audit = make_natural_replacements(x, chosen, epoch)
            rolled_pos = torch.roll(native_pos, shifts=1, dims=0)
            rolled_neg = torch.roll(native_neg, shifts=1, dims=0)
            restored_pos = torch.roll(rolled_pos, shifts=-1, dims=0)
            restored_neg = torch.roll(rolled_neg, shifts=-1, dims=0)
            positions_pos = rolled_pos if arm == "control" else native_pos
            positions_neg = rolled_neg if arm == "control" else native_neg

            optimizer.zero_grad(set_to_none=True)
            language_logits = model.standard_logits(x)
            language_loss = F.cross_entropy(
                language_logits[..., 1:].reshape(-1, language_logits.size(-1) - 1),
                y.reshape(-1) - 1,
                label_smoothing=0.10,
            )
            detector_logits, diagnostics = model.replacement_logits(corrupted)
            detector_loss, _, detector_targets = selected_detection_loss(
                detector_logits, positions_pos, positions_neg
            )
            if not bool(diagnostics["finite"]):
                raise G437.GateError("nonfinite replacement detector")
            if arm != "anchor":
                aux_gradients = torch.autograd.grad(
                    detector_loss,
                    [*base_parameters, *detector_parameters],
                    retain_graph=True,
                    allow_unused=True,
                )
                body_grads = aux_gradients[: len(base_parameters)]
                detector_grads = aux_gradients[len(base_parameters) :]
                aux_body_finite += int(all(
                    gradient is None or bool(torch.isfinite(gradient).all()) for gradient in body_grads
                ))
                aux_body_nonzero += int(sum(
                    int(torch.count_nonzero(gradient)) for gradient in body_grads if gradient is not None
                ) > 0)
                detector_finite += int(all(
                    gradient is None or bool(torch.isfinite(gradient).all()) for gradient in detector_grads
                ))
                detector_nonzero += int(sum(
                    int(torch.count_nonzero(gradient)) for gradient in detector_grads if gradient is not None
                ) > 0)
                total_loss = language_loss + detector_loss
            else:
                total_loss = language_loss + detector_loss.detach() * 0.0
            if not torch.isfinite(total_loss):
                raise G437.GateError("nonfinite 484P training loss")
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            clamp_latents(model)
            language_sum += float(language_loss.detach())
            detector_sum += float(detector_loss.detach())
            batches += 1
            steps += 1
            seen += int(y.numel())
            for key, value in audit.items():
                audit_totals[key] += int(value)
            audit_totals["control_roll_restore_mismatches"] += int(
                torch.count_nonzero(restored_pos != native_pos)
                + torch.count_nonzero(restored_neg != native_neg)
            )
            native_all = torch.cat((native_pos, native_neg), dim=1)
            rolled_all = torch.cat((rolled_pos, rolled_neg), dim=1)
            audit_totals["control_position_multiset_mismatches"] += int(
                torch.count_nonzero(
                    torch.sort(native_all.reshape(-1)).values
                    != torch.sort(rolled_all.reshape(-1)).values
                )
            )
            audit_totals["control_positive_count_error"] += abs(
                int(torch.count_nonzero(detector_targets == 1)) - int(detector_targets.numel() // 2)
            )
        history.append({
            "epoch": epoch + 1,
            "mean_language_loss": language_sum / max(batches, 1),
            "mean_detector_loss": detector_sum / max(batches, 1),
        })
    final_vector = torch.cat([value.detach().reshape(-1).cpu() for value in model.parameters()])
    final_signs = detector_signs(model)
    sign_flip = float(torch.stack([
        (initial_signs[name] != final_signs[name]).float().mean() for name in initial_signs
    ]).mean())
    return {
        "steps": steps,
        "seen_next_tokens": seen,
        "parameter_changed_fraction": float((initial_vector != final_vector).float().mean()),
        "qkv_sign_flip_fraction": sign_flip,
        "aux_body_finite_steps": aux_body_finite,
        "aux_body_nonzero_steps": aux_body_nonzero,
        "detector_finite_gradient_steps": detector_finite,
        "detector_nonzero_gradient_steps": detector_nonzero,
        "nonfinite_parameters": int(sum(torch.count_nonzero(~parameter.isfinite()).item() for parameter in model.parameters())),
        "history": history,
        **audit_totals,
    }


def int6_bits(word: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    integer = torch.round(word * 8.0).to(torch.int64)
    unsigned = integer & 63
    return integer, torch.stack([(unsigned >> shift) & 1 for shift in range(6)], dim=-1)


@torch.no_grad()
def xnor_audit(
    model: ReplacementAuxGLIM,
    data: dict[str, Any],
    seq_len: int,
    device: torch.device,
) -> dict[str, Any]:
    # Use the registered training batch shape.  A two-row audit can contain a
    # whole repeated 8-character block and falsely provide no different donor.
    chosen = np.arange(min(G437.BATCH_SIZE, len(data["val_starts"])), dtype=np.int64)
    x, _ = G437.pack(data["val_ids"], data["val_starts"][chosen], seq_len, device)
    corrupted, _, _, corruption = make_natural_replacements(x, chosen, 0)
    _, diagnostics = model.replacement_logits(corrupted)
    query, key = diagnostics["query"], diagnostics["key"]
    q_int, q_bits = int6_bits(query)
    k_int, k_bits = int6_bits(key)
    direct = (q_int.unsqueeze(-2) * k_int.unsqueeze(-3)).sum(-1)
    matches = torch.zeros_like(direct)
    for i, ci in enumerate(COEFFICIENTS):
        for j, cj in enumerate(COEFFICIENTS):
            count = (q_bits[..., i].unsqueeze(-2) == k_bits[..., j].unsqueeze(-3)).sum(-1)
            matches.add_(ci * cj * count.to(torch.int64))
    rebuilt = (matches - HEAD_DIM - q_int.sum(-1).unsqueeze(-1) - k_int.sum(-1).unsqueeze(-2)) // 2
    attention = diagnostics["attention"]
    diagonal = torch.eye(seq_len, dtype=torch.bool, device=device).view(1, 1, seq_len, seq_len)
    qkv_mismatch = sum(
        int(torch.count_nonzero(value != model.core.fixed_word(value)))
        for value in (query, key, diagnostics["value"])
    )
    return {
        "q3_dot_xnor_mismatches": int(torch.count_nonzero(direct != rebuilt)),
        "qkv_q3_mismatches": qkv_mismatch,
        "self_attention_nonzero": int(torch.count_nonzero(attention.masked_select(diagonal))),
        "row_sum_max_error": float((attention.sum(-1) - 1.0).abs().max()),
        "tested_scores": int(direct.numel()),
        "xnor_plane_pairs_per_score": 36,
        "corruption": corruption,
    }


def binary_auc(positive: np.ndarray, negative: np.ndarray) -> float:
    comparisons = positive[:, None] - negative[None, :]
    return float((np.mean(comparisons > 0) + 0.5 * np.mean(comparisons == 0)))


@torch.no_grad()
def detector_evaluation(
    models: dict[str, ReplacementAuxGLIM],
    data: dict[str, Any],
    seq_len: int,
    device: torch.device,
) -> dict[str, Any]:
    windows = min(32, len(data["val_starts"]))
    results: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}
    for arm, model in models.items():
        model.eval()
        positive_values: list[np.ndarray] = []
        negative_values: list[np.ndarray] = []
        hard_values: list[np.ndarray] = []
        for offset in range(0, windows, G437.BATCH_SIZE):
            chosen = np.arange(offset, min(offset + G437.BATCH_SIZE, windows), dtype=np.int64)
            x, _ = G437.pack(data["val_ids"], data["val_starts"][chosen], seq_len, device)
            corrupted, positive, negative, _ = make_natural_replacements(x, chosen, 0)
            logits, _ = model.replacement_logits(corrupted)
            pos = logits.gather(1, positive)
            neg = logits.gather(1, negative)
            positive_values.append(pos.cpu().numpy().reshape(-1))
            negative_values.append(neg.cpu().numpy().reshape(-1))
            hard_values.append(torch.cat((pos > 0, neg > 0), dim=1).cpu().numpy().reshape(-1))
        positive = np.concatenate(positive_values)
        negative = np.concatenate(negative_values)
        hard = np.concatenate(hard_values)
        balanced_accuracy = 0.5 * (float(np.mean(positive > 0)) + float(np.mean(negative <= 0)))
        results[arm] = {
            "auc": binary_auc(positive, negative),
            "balanced_accuracy": balanced_accuracy,
            "positive_examples": int(len(positive)),
            "negative_examples": int(len(negative)),
        }
        predictions[arm] = hard
    results["main_control_hard_difference_fraction"] = float(
        np.mean(predictions["main"] != predictions["control"])
    )
    return results


@torch.no_grad()
def standard_activation(
    models: dict[str, ReplacementAuxGLIM],
    data: dict[str, Any],
    seq_len: int,
    device: torch.device,
) -> dict[str, float]:
    differences = {"control": 0, "anchor": 0}
    total = 0
    for offset in range(0, len(data["val_starts"]), G437.BATCH_SIZE):
        starts = data["val_starts"][offset : offset + G437.BATCH_SIZE]
        x, _ = G437.pack(data["val_ids"], starts, seq_len, device)
        main = models["main"].standard_logits(x).argmax(-1)
        for other in differences:
            prediction = models[other].standard_logits(x).argmax(-1)
            differences[other] += int(torch.count_nonzero(main != prediction))
        total += int(main.numel())
    return {
        "main_control_standard_argmax_difference_fraction": differences["control"] / max(total, 1),
        "main_anchor_standard_argmax_difference_fraction": differences["anchor"] / max(total, 1),
    }


def run(self_test: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise G437.GateError("484P requires CUDA")
    if G437.sha256_file(G437.CHECKPOINT) != G437.EXPECTED_CHECKPOINT:
        raise G437.GateError("checkpoint hash mismatch")
    device = torch.device("cuda")
    core = G437.import_file(G437.CORE_PATH, "glim3_484_core")
    core.DEVICE = device
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    payload = torch.load(G437.CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    char2idx = payload["char2idx"]
    idx2char = {index: char for char, index in char2idx.items()}
    frame_table = core.build_frame_table(idx2char)
    train_windows = 4 if self_test else G437.TRAIN_WINDOWS
    val_windows = 4 if self_test else G437.VAL_WINDOWS
    seq_len = 8 if self_test else G437.SEQ_LEN
    epochs = 1 if self_test else G437.EPOCHS
    data = G437.load_data(char2idx, train_windows, val_windows, seq_len)
    if data["audit"]["train_oov"] or data["audit"]["validation_oov"]:
        raise G437.GateError("OOV in registered data")

    torch.manual_seed(G437.INIT_SEED)
    torch.cuda.manual_seed_all(G437.INIT_SEED)
    template = ReplacementAuxGLIM(core, frame_table)
    initial_state = copy.deepcopy(template.state_dict())
    initial_digest = G437.tensor_digest(initial_state)
    del template
    models = {
        arm: make_model(core, frame_table, initial_state, device)
        for arm in ("main", "control", "anchor")
    }
    initial_equal = {
        arm: G437.tensor_digest(model.state_dict()) == initial_digest for arm, model in models.items()
    }
    training = {
        arm: train_arm(arm, models[arm], data, seq_len, epochs, device, started)
        for arm in ("main", "control", "anchor")
    }
    xnor = xnor_audit(models["main"], data, seq_len, device)
    detection = detector_evaluation(models, data, seq_len, device)
    activation = standard_activation(models, data, seq_len, device)
    input_gates = {
        "initial_state_equal": all(initial_equal.values()),
        "oov_zero": data["audit"]["train_oov"] == data["audit"]["validation_oov"] == 0,
        "train_validation_overlap_zero": data["audit"]["train_validation_overlap"] == 0,
        "corruption_exact": all(
            xnor["corruption"][key] == 0 for key in (
                "changed_target_mismatches", "nonreplacement_id_mismatches",
                "replacement_count_error", "donor_nonpositive_ids", "source_nonpositive_ids",
                "positive_negative_position_collisions",
            )
        ),
        "training_corruption_exact": all(
            training[arm][key] == 0
            for arm in ("main", "control", "anchor")
            for key in (
                "changed_target_mismatches", "nonreplacement_id_mismatches",
                "replacement_count_error", "donor_nonpositive_ids", "source_nonpositive_ids",
                "positive_negative_position_collisions", "control_roll_restore_mismatches",
                "control_position_multiset_mismatches", "control_positive_count_error",
            )
        ),
        "no_external_human_candidate": True,
    }
    direct_gates = {
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "qkv_q3_exact": xnor["qkv_q3_mismatches"] == 0,
        "self_excluded": xnor["self_attention_nonzero"] == 0,
        "rows_normalized": xnor["row_sum_max_error"] <= 1e-6,
        "positive_negative_present": detection["main"]["positive_examples"] > 0 and detection["main"]["negative_examples"] > 0,
        "main_auc_ge_0_75": detection["main"]["auc"] >= 0.75,
        "main_balanced_accuracy_ge_0_70": detection["main"]["balanced_accuracy"] >= 0.70,
        "main_control_balanced_accuracy_gap_ge_20pp": (
            detection["main"]["balanced_accuracy"] - detection["control"]["balanced_accuracy"] >= 0.20
        ),
        "main_control_detection_difference_ge_20pct": detection["main_control_hard_difference_fraction"] >= 0.20,
        "main_qkv_signs_changed": training["main"]["qkv_sign_flip_fraction"] > 0,
        "control_qkv_signs_changed": training["control"]["qkv_sign_flip_fraction"] > 0,
        "aux_body_gradients_exact": all(
            training[arm]["aux_body_finite_steps"] == training[arm]["aux_body_nonzero_steps"] == training[arm]["steps"]
            for arm in ("main", "control")
        ),
        "detector_gradients_exact": all(
            training[arm]["detector_finite_gradient_steps"] == training[arm]["detector_nonzero_gradient_steps"] == training[arm]["steps"]
            for arm in ("main", "control")
        ),
        "main_control_standard_argmax_difference_ge_5pct": activation["main_control_standard_argmax_difference_fraction"] >= 0.05,
        "main_anchor_standard_argmax_difference_ge_5pct": activation["main_anchor_standard_argmax_difference_fraction"] >= 0.05,
        "parameters_finite": all(training[arm]["nonfinite_parameters"] == 0 for arm in training),
    }
    quality = None
    if self_test or (all(input_gates.values()) and all(direct_gates.values())):
        quality = G437.evaluate_quality(models, data, seq_len, device, started)
    elapsed = time.perf_counter() - started
    budget_gate = elapsed <= G437.DEADLINE_SECONDS
    if self_test:
        verdict = "GLIM3_484P_SELF_TEST_PASS" if quality is not None else "GLIM3_484P_SELF_TEST_FAIL"
    elif not all(input_gates.values()) or not budget_gate:
        verdict = "GLIM3_484P_INVALID"
    elif not all(direct_gates.values()):
        verdict = "GLIM3_484P_NO_SCORE_STOP"
    elif quality is not None and quality["quality_gate_pass"]:
        verdict = "GLIM3_484P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT"
    else:
        verdict = "GLIM3_484P_QUALITY_FAIL_CLOSE_NATURAL_REPLACEMENT_DETECTION"
    result = {
        "verdict": verdict,
        "code_version": CODE_VERSION,
        "configuration": {
            "dim": G437.DIM,
            "layers": 2,
            "sequence_length": seq_len,
            "train_windows": train_windows,
            "validation_windows": val_windows,
            "epochs": epochs,
            "block": BLOCK,
            "heads": HEADS,
            "head_dim": HEAD_DIM,
            "generator_free_natural_donor": True,
            "detector_removed_at_inference": True,
            "qkv_q3": True,
            "qk_xnor_plane_pairs": 36,
        },
        "data": data["audit"],
        "initial_state_equal": initial_equal,
        "training": training,
        "xnor": xnor,
        "detection": detection,
        "activation": activation,
        "input_gates": input_gates,
        "direct_gates": direct_gates,
        "quality": quality,
        "elapsed_seconds": elapsed,
        "budget_le_600_seconds": budget_gate,
        "asset_hashes": {
            "code": G437.sha256_file(Path(__file__)),
            "card": G437.sha256_file(CARD),
            "checkpoint": G437.sha256_file(G437.CHECKPOINT),
            "core": G437.sha256_file(G437.CORE_PATH),
        },
        "claim_boundary": "same-origin dim64 two-layer GLIM primary screen; independent split required",
    }
    G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_484P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        arms = result["quality"]["arms"]
        print(f"품질 개선 후보: BPC {arms['anchor']['bpc']:.6f} -> {arms['main']['bpc']:.6f}")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
