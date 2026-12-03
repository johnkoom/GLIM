#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 474P: causal int6 regret ledger chooses standard or Q3 relation path."""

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
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE as G460
import GLIM3_470P_Q3_RELATION_COUNTERFACTUAL_HARD_ARBITRATION_GATE as G470


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_474P_Q3관계_인과적후회장부_전문가선택_CARD.md"
OUTPUT = ROOT / "_glim3_474p_local" / "glim3_474p_results.json"
CODE_VERSION = "GLIM3_474P_Q3_RELATION_CAUSAL_REGRET_LEDGER_GATE_V1"
DIRECT_PROBE_WINDOWS = 32
TRUST_MIN = -32
TRUST_MAX = 31


class CausalRegretGLIM(G437.JointGLIM):
    def standard_outputs(self, token_ids: torch.Tensor):
        identity = self.base.encode_ids(token_ids)
        first = self.base.context_layers[0](identity, context_mode="full")
        final = self.base.context_layers[1](first, context_mode="full")
        logits = self.base.score_states(final)
        return logits, first, final

    def relation_from_first(
        self, first: torch.Tensor, value_ownership_control: bool
    ):
        middle, diagnostics = self.relation(first, value_ownership_control)
        final = self.base.context_layers[1](middle, context_mode="full")
        logits = self.base.score_states(final)
        return logits, middle, final, diagnostics

    def branch_outputs(
        self, token_ids: torch.Tensor, value_ownership_control: bool = False
    ) -> dict[str, torch.Tensor]:
        standard_logits, first, standard_final = self.standard_outputs(token_ids)
        relation_logits, middle, relation_final, diagnostics = self.relation_from_first(
            first, value_ownership_control
        )
        return {
            "standard_logits": standard_logits,
            "first": first,
            "standard_final": standard_final,
            "relation_logits": relation_logits,
            "middle": middle,
            "relation_final": relation_final,
            "diagnostics": diagnostics,
        }

    def forward(
        self,
        token_ids: torch.Tensor,
        relation_enabled: bool,
        value_ownership_control: bool = False,
        return_internal: bool = False,
    ):
        standard_logits, first, standard_final = self.standard_outputs(token_ids)
        if relation_enabled:
            relation_logits, middle, relation_final, diagnostics = self.relation_from_first(
                first, value_ownership_control
            )
            logits = relation_logits
            final = relation_final
        else:
            middle = first
            final = standard_final
            logits = standard_logits
            diagnostics = {
                "relation": None,
                "relation_word": torch.zeros_like(first),
                "gate": torch.zeros(G437.DIM, device=first.device),
                "selected_fraction": torch.zeros((), device=first.device),
                "mid_state_change": torch.zeros((), device=first.device),
                "finite": torch.isfinite(final).all(),
            }
        if return_internal:
            return logits, first, middle, final, diagnostics
        return logits


def _digest_module(module: torch.nn.Module) -> str:
    return G470._parameter_digest(module)


def train_arm(
    arm: str,
    model: CausalRegretGLIM,
    data: dict[str, Any],
    seq_len: int,
    epochs: int,
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    base_named = list(model.base.named_parameters())
    relation_named = list(model.relation.named_parameters())
    base_parameters = [parameter for _, parameter in base_named]
    relation_parameters = [parameter for _, parameter in relation_named]
    initial_vector = torch.cat(
        [value.detach().reshape(-1).cpu() for value in model.parameters()]
    )
    initial_relation_sign = G437.relation_signs(model)
    base_optimizer = torch.optim.AdamW(
        base_parameters, lr=G437.LR, weight_decay=G437.WEIGHT_DECAY
    )
    relation_optimizer = None
    if arm != "anchor":
        relation_optimizer = torch.optim.AdamW(
            relation_parameters, lr=G437.LR, weight_decay=G437.WEIGHT_DECAY
        )

    order_rng = np.random.default_rng(G437.ORDER_SEED)
    base_loss_hex: list[str] = []
    relation_loss_hex: list[str] = []
    history: list[dict[str, float]] = []
    cross_gradient_nonzero = 0
    qk_gradient_norm_sum = 0.0
    auxiliary_steps = 0
    steps = seen = 0
    model.train()

    for epoch in range(epochs):
        order = order_rng.permutation(len(data["train_starts"]))
        base_sum = relation_sum = 0.0
        batches = 0
        for offset in range(0, len(order), G437.BATCH_SIZE):
            if time.perf_counter() - started > G437.DEADLINE_SECONDS:
                raise G437.GateError(f"deadline exceeded while training {arm}")
            chosen = order[offset : offset + G437.BATCH_SIZE]
            x, y = G437.pack(
                data["train_ids"], data["train_starts"][chosen], seq_len, device
            )

            base_optimizer.zero_grad(set_to_none=True)
            if relation_optimizer is not None:
                relation_optimizer.zero_grad(set_to_none=True)
            standard_logits, _, _ = model.standard_outputs(x)
            base_loss = G470._smoothed_ce(standard_logits, y)
            base_loss.backward()
            cross_gradient_nonzero += G470._none_or_zero(relation_parameters)
            torch.nn.utils.clip_grad_norm_(base_parameters, 1.0)
            base_optimizer.step()
            G470._clamp_named(base_named)
            base_loss_hex.append(float(base_loss.detach()).hex())

            relation_value = 0.0
            if relation_optimizer is not None:
                base_optimizer.zero_grad(set_to_none=True)
                relation_optimizer.zero_grad(set_to_none=True)
                for parameter in base_parameters:
                    parameter.requires_grad_(False)
                with torch.no_grad():
                    _, first, _ = model.standard_outputs(x)
                relation_logits, _, _, _ = model.relation_from_first(
                    first.detach(), False
                )
                relation_loss = G470._smoothed_ce(relation_logits, y)
                relation_loss.backward()
                cross_gradient_nonzero += G470._none_or_zero(base_parameters)
                qk_norm = 0.0
                for name in ("query_shadow", "key_shadow"):
                    gradient = getattr(model.relation, name).grad
                    if gradient is not None:
                        qk_norm += float(gradient.detach().norm())
                qk_gradient_norm_sum += qk_norm
                torch.nn.utils.clip_grad_norm_(relation_parameters, 1.0)
                relation_optimizer.step()
                G470._clamp_named(relation_named)
                for parameter in base_parameters:
                    parameter.requires_grad_(True)
                relation_value = float(relation_loss.detach())
                relation_loss_hex.append(relation_value.hex())
                auxiliary_steps += 1

            if not torch.isfinite(base_loss):
                raise G437.GateError(f"nonfinite base loss in {arm}")
            base_sum += float(base_loss.detach())
            relation_sum += relation_value
            batches += 1
            steps += 1
            seen += int(y.numel())
        history.append({
            "epoch": epoch + 1,
            "mean_standard_loss": base_sum / max(batches, 1),
            "mean_relation_loss": relation_sum / max(batches, 1),
        })

    final_vector = torch.cat(
        [value.detach().reshape(-1).cpu() for value in model.parameters()]
    )
    final_relation_sign = G437.relation_signs(model)
    relation_sign_flip = float(torch.stack([
        (final_relation_sign[name] != initial_relation_sign[name]).float().mean()
        for name in initial_relation_sign
    ]).mean())
    return {
        "steps": steps,
        "seen_next_tokens": seen,
        "next_target_objective_reads": seen if arm == "anchor" else seen * 2,
        "parameter_changed_fraction": float(
            (final_vector != initial_vector).float().mean()
        ),
        "relation_sign_flip_fraction": relation_sign_flip,
        "nonfinite_parameters": int(sum(
            torch.count_nonzero(~parameter.detach().isfinite()).item()
            for parameter in model.parameters()
        )),
        "base_parameter_digest": _digest_module(model.base),
        "relation_parameter_digest": _digest_module(model.relation),
        "base_optimizer_digest": G470._optimizer_digest(
            base_optimizer, base_parameters
        ),
        "relation_optimizer_digest": (
            None
            if relation_optimizer is None
            else G470._optimizer_digest(relation_optimizer, relation_parameters)
        ),
        "standard_loss_hex": base_loss_hex,
        "relation_loss_hex": relation_loss_hex,
        "cross_gradient_nonzero_values": cross_gradient_nonzero,
        "relation_qk_gradient_norm_mean": qk_gradient_norm_sum
        / max(auxiliary_steps, 1),
        "history": history,
    }


@torch.no_grad()
def causal_regret_selection(
    standard_logits: torch.Tensor,
    relation_logits: torch.Tensor,
    targets: torch.Tensor,
) -> dict[str, torch.Tensor]:
    standard_nll = G470._raw_nll(standard_logits, targets)
    relation_nll = G470._raw_nll(relation_logits, targets)
    update = torch.sign(standard_nll - relation_nll).to(torch.int64)
    batch, length = targets.shape
    register = torch.zeros(batch, dtype=torch.int64, device=targets.device)
    gates: list[torch.Tensor] = []
    register_before: list[torch.Tensor] = []
    for position in range(length):
        register_before.append(register.clone())
        gates.append(register > 0)
        register = torch.clamp(
            register + update[:, position], TRUST_MIN, TRUST_MAX
        )
    gate = torch.stack(gates, dim=1)
    states = torch.stack(register_before, dim=1)
    selected_nll = torch.where(gate, relation_nll, standard_nll)
    standard_argmax = standard_logits.argmax(-1)
    relation_argmax = relation_logits.argmax(-1)
    selected_argmax = torch.where(gate, relation_argmax, standard_argmax)
    return {
        "standard_nll": standard_nll,
        "relation_nll": relation_nll,
        "update": update,
        "gate": gate,
        "register_before": states,
        "selected_nll": selected_nll,
        "selected_argmax": selected_argmax,
        "standard_argmax": standard_argmax,
        "relation_argmax": relation_argmax,
    }


def _balanced_accuracy(prediction: torch.Tensor, target: torch.Tensor) -> float:
    target = target.bool()
    positive = target
    negative = ~target
    if not bool(positive.any()) or not bool(negative.any()):
        return 0.0
    true_positive = (prediction & positive).sum().float() / positive.sum()
    true_negative = ((~prediction) & negative).sum().float() / negative.sum()
    return float(0.5 * (true_positive + true_negative))


@torch.no_grad()
def regret_algorithm_self_test() -> dict[str, Any]:
    generator = torch.Generator(device="cpu").manual_seed(474_001)
    standard = torch.randn(3, 7, 11, generator=generator)
    relation = torch.randn(3, 7, 11, generator=generator)
    targets = torch.randint(0, 11, (3, 7), generator=generator)
    result = causal_regret_selection(standard, relation, targets)
    recurrence_mismatches = 0
    if targets.size(1) > 1:
        expected = torch.clamp(
            result["register_before"][:, :-1] + result["update"][:, :-1],
            TRUST_MIN,
            TRUST_MAX,
        )
        recurrence_mismatches = int(torch.count_nonzero(
            expected != result["register_before"][:, 1:]
        ))
    current_future_target_gate_mismatches = 0
    for position in range(targets.size(1)):
        changed = targets.clone()
        changed[:, position:] = (changed[:, position:] + 1) % standard.size(-1)
        changed_result = causal_regret_selection(standard, relation, changed)
        current_future_target_gate_mismatches += int(torch.count_nonzero(
            changed_result["gate"][:, : position + 1]
            != result["gate"][:, : position + 1]
        ))
    audit = {
        "recurrence_mismatches": recurrence_mismatches,
        "gate0_nonzero": int(torch.count_nonzero(result["gate"][:, 0])),
        "trust_out_of_range": int(torch.count_nonzero(
            (result["register_before"] < TRUST_MIN)
            | (result["register_before"] > TRUST_MAX)
        )),
        "current_future_target_gate_mismatches": current_future_target_gate_mismatches,
        "gate_dtype_bool": result["gate"].dtype == torch.bool,
        "update_dtype_int64": result["update"].dtype == torch.int64,
    }
    audit["pass"] = bool(
        audit["recurrence_mismatches"] == 0
        and audit["gate0_nonzero"] == 0
        and audit["trust_out_of_range"] == 0
        and audit["current_future_target_gate_mismatches"] == 0
        and audit["gate_dtype_bool"]
        and audit["update_dtype_int64"]
    )
    return audit


@torch.no_grad()
def _collect_regret(
    models: dict[str, CausalRegretGLIM],
    data: dict[str, Any],
    starts: np.ndarray,
    seq_len: int,
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    windows: dict[str, list[np.ndarray]] = {
        "main_nll": [], "control_nll": [], "standard_nll": [],
        "main_accuracy": [], "control_accuracy": [], "standard_accuracy": [],
    }
    counts = {
        "positions": 0,
        "main_gate_on": 0,
        "control_gate_on": 0,
        "main_control_gate_difference": 0,
        "main_positive_update": 0,
        "main_negative_update": 0,
        "main_zero_update": 0,
        "control_positive_update": 0,
        "control_negative_update": 0,
        "control_zero_update": 0,
        "relation_standard_argmax_difference": 0,
        "ownership_relation_argmax_difference": 0,
        "trust_out_of_range": 0,
        "gate0_nonzero": 0,
        "recurrence_mismatches": 0,
        "current_target_gate_reads": 0,
    }
    main_gate_all: list[torch.Tensor] = []
    control_gate_all: list[torch.Tensor] = []
    real_target_all: list[torch.Tensor] = []
    relation_logit_max_error = 0.0
    standard_logit_max_error = 0.0

    for offset in range(0, len(starts), G437.BATCH_SIZE):
        if time.perf_counter() - started > G437.DEADLINE_SECONDS:
            raise G437.GateError("deadline exceeded in causal regret evaluation")
        chosen = starts[offset : offset + G437.BATCH_SIZE]
        x, y = G437.pack(data["val_ids"], chosen, seq_len, device)
        main_branch = models["main"].branch_outputs(x, False)
        control_branch = models["control"].branch_outputs(x, True)
        anchor_standard, _, _ = models["anchor"].standard_outputs(x)
        standard_logit_max_error = max(
            standard_logit_max_error,
            float((main_branch["standard_logits"] - control_branch["standard_logits"]).abs().max()),
            float((main_branch["standard_logits"] - anchor_standard).abs().max()),
        )
        relation_logit_max_error = max(
            relation_logit_max_error,
            float((main_branch["relation_logits"] - control_branch["relation_logits"]).abs().max()),
        )
        main = causal_regret_selection(
            main_branch["standard_logits"], main_branch["relation_logits"], y
        )
        control = causal_regret_selection(
            control_branch["standard_logits"], control_branch["relation_logits"], y
        )
        positions = int(y.numel())
        counts["positions"] += positions
        counts["main_gate_on"] += int(torch.count_nonzero(main["gate"]))
        counts["control_gate_on"] += int(torch.count_nonzero(control["gate"]))
        counts["main_control_gate_difference"] += int(
            torch.count_nonzero(main["gate"] != control["gate"])
        )
        for prefix, result in (("main", main), ("control", control)):
            counts[f"{prefix}_positive_update"] += int(torch.count_nonzero(result["update"] > 0))
            counts[f"{prefix}_negative_update"] += int(torch.count_nonzero(result["update"] < 0))
            counts[f"{prefix}_zero_update"] += int(torch.count_nonzero(result["update"] == 0))
        counts["relation_standard_argmax_difference"] += int(torch.count_nonzero(
            main["relation_argmax"] != main["standard_argmax"]
        ))
        counts["ownership_relation_argmax_difference"] += int(torch.count_nonzero(
            main["relation_argmax"] != control["relation_argmax"]
        ))
        counts["trust_out_of_range"] += int(torch.count_nonzero(
            (main["register_before"] < TRUST_MIN)
            | (main["register_before"] > TRUST_MAX)
            | (control["register_before"] < TRUST_MIN)
            | (control["register_before"] > TRUST_MAX)
        ))
        counts["gate0_nonzero"] += int(
            torch.count_nonzero(main["gate"][:, 0])
            + torch.count_nonzero(control["gate"][:, 0])
        )
        if seq_len > 1:
            main_expected = torch.clamp(
                main["register_before"][:, :-1] + main["update"][:, :-1],
                TRUST_MIN, TRUST_MAX,
            )
            control_expected = torch.clamp(
                control["register_before"][:, :-1] + control["update"][:, :-1],
                TRUST_MIN, TRUST_MAX,
            )
            counts["recurrence_mismatches"] += int(
                torch.count_nonzero(main_expected != main["register_before"][:, 1:])
                + torch.count_nonzero(control_expected != control["register_before"][:, 1:])
            )
        main_gate_all.append(main["gate"].cpu())
        control_gate_all.append(control["gate"].cpu())
        real_target_all.append((main["update"] > 0).cpu())
        for name, result in (("main", main), ("control", control)):
            window_nll = result["selected_nll"].mean(1).cpu().numpy()
            window_accuracy = (result["selected_argmax"] == y).float().mean(1).cpu().numpy()
            windows[f"{name}_nll"].append(window_nll)
            windows[f"{name}_accuracy"].append(window_accuracy)
        windows["standard_nll"].append(main["standard_nll"].mean(1).cpu().numpy())
        windows["standard_accuracy"].append(
            (main["standard_argmax"] == y).float().mean(1).cpu().numpy()
        )

    merged = {name: np.concatenate(values).astype(np.float64) for name, values in windows.items()}
    main_gate = torch.cat(main_gate_all, dim=0)
    control_gate = torch.cat(control_gate_all, dim=0)
    real_target = torch.cat(real_target_all, dim=0)
    return {
        "windows": merged,
        "positions": counts["positions"],
        "main_gate_on_fraction": counts["main_gate_on"] / max(counts["positions"], 1),
        "control_gate_on_fraction": counts["control_gate_on"] / max(counts["positions"], 1),
        "main_control_gate_difference_fraction": counts["main_control_gate_difference"] / max(counts["positions"], 1),
        "main_positive_update_fraction": counts["main_positive_update"] / max(counts["positions"], 1),
        "main_negative_update_fraction": counts["main_negative_update"] / max(counts["positions"], 1),
        "main_zero_update_fraction": counts["main_zero_update"] / max(counts["positions"], 1),
        "control_positive_update_fraction": counts["control_positive_update"] / max(counts["positions"], 1),
        "control_negative_update_fraction": counts["control_negative_update"] / max(counts["positions"], 1),
        "control_zero_update_fraction": counts["control_zero_update"] / max(counts["positions"], 1),
        "relation_standard_argmax_difference_fraction": counts["relation_standard_argmax_difference"] / max(counts["positions"], 1),
        "ownership_relation_argmax_difference_fraction": counts["ownership_relation_argmax_difference"] / max(counts["positions"], 1),
        "trust_out_of_range": counts["trust_out_of_range"],
        "gate0_nonzero": counts["gate0_nonzero"],
        "recurrence_mismatches": counts["recurrence_mismatches"],
        "current_target_gate_reads": counts["current_target_gate_reads"],
        "main_gate_balanced_accuracy": _balanced_accuracy(main_gate, real_target),
        "control_gate_balanced_accuracy_on_real_target": _balanced_accuracy(control_gate, real_target),
        "standard_logit_max_error": standard_logit_max_error,
        "main_control_relation_logit_max_error": relation_logit_max_error,
    }


def _comparison(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    difference = left - right
    wins = float(np.mean(difference < 0))
    losses = float(np.mean(difference > 0))
    return {
        "mean_nll_difference": float(difference.mean()),
        "mean_nll_improvement": float(-difference.mean()),
        "window_win_fraction": wins,
        "window_loss_fraction": losses,
        "window_net_win_percentage_points": 100.0 * (wins - losses),
    }


@torch.no_grad()
def activation_audit(models, data, seq_len, device, started):
    starts = np.asarray(data["val_starts"][:DIRECT_PROBE_WINDOWS], dtype=np.int64)
    collected = _collect_regret(models, data, starts, seq_len, device, started)
    windows = collected.pop("windows")
    main_control = _comparison(windows["main_nll"], windows["control_nll"])
    main_standard = _comparison(windows["main_nll"], windows["standard_nll"])
    return {
        **collected,
        "direct_probe_windows": int(len(starts)),
        "main_mean_ce": float(windows["main_nll"].mean()),
        "control_mean_ce": float(windows["control_nll"].mean()),
        "standard_mean_ce": float(windows["standard_nll"].mean()),
        "main_mean_accuracy": float(windows["main_accuracy"].mean()),
        "control_mean_accuracy": float(windows["control_accuracy"].mean()),
        "standard_mean_accuracy": float(windows["standard_accuracy"].mean()),
        "main_vs_control": main_control,
        "main_vs_standard": main_standard,
        "trust_dtype": "int64_container_signed_int6_range",
        "trust_minimum": TRUST_MIN,
        "trust_maximum": TRUST_MAX,
        "gate_uses_targets_strictly_before_position": True,
    }


def direct_gate(activation, xnor, training):
    main = training["main"]
    control = training["control"]
    anchor = training["anchor"]
    base_exact = (
        main["base_parameter_digest"] == control["base_parameter_digest"]
        == anchor["base_parameter_digest"]
        and main["base_optimizer_digest"] == control["base_optimizer_digest"]
        == anchor["base_optimizer_digest"]
        and main["standard_loss_hex"] == control["standard_loss_hex"]
        == anchor["standard_loss_hex"]
    )
    relation_exact = (
        main["relation_parameter_digest"] == control["relation_parameter_digest"]
        and main["relation_optimizer_digest"] == control["relation_optimizer_digest"]
        and main["relation_loss_hex"] == control["relation_loss_hex"]
    )
    checks = {
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "qkv_q3_exact": xnor["qkv_q3_mismatches"] == 0,
        "causal_attention_exact": xnor["causal_mask_nonzero_values"] == 0,
        "attention_rows_normalized": xnor["attention_row_sum_max_error"] <= 1e-6,
        "multi_source_active": xnor["multi_source_query_fraction"] >= 0.20,
        "finite_attention": xnor["nonfinite_values"] == 0,
        "base_training_exact": base_exact,
        "relation_training_exact": relation_exact,
        "standard_logits_exact": activation["standard_logit_max_error"] == 0,
        "relation_ownership_changes_logits": activation["main_control_relation_logit_max_error"] > 0,
        "gradient_isolation_exact": all(
            training[arm]["cross_gradient_nonzero_values"] == 0
            for arm in training
        ),
        "relation_qk_learns": (
            main["relation_qk_gradient_norm_mean"] > 0
            and main["relation_sign_flip_fraction"] > 0
        ),
        "finite_parameters": all(
            training[arm]["nonfinite_parameters"] == 0 for arm in training
        ),
        "trust_range_exact": activation["trust_out_of_range"] == 0,
        "gate_starts_standard": activation["gate0_nonzero"] == 0,
        "trust_recurrence_exact": activation["recurrence_mismatches"] == 0,
        "no_current_target_gate_read": (
            activation["current_target_gate_reads"] == 0
            and activation["gate_uses_targets_strictly_before_position"]
        ),
        "both_experts_win_often": (
            activation["main_positive_update_fraction"] >= 0.20
            and activation["main_negative_update_fraction"] >= 0.20
        ),
        "gate_not_collapsed": 0.05 <= activation["main_gate_on_fraction"] <= 0.95,
        "ownership_changes_gate": activation["main_control_gate_difference_fraction"] >= 0.05,
        "temporal_reuse_balanced_accuracy": activation["main_gate_balanced_accuracy"] >= 0.55,
        "temporal_reuse_beats_control": (
            activation["main_gate_balanced_accuracy"]
            - activation["control_gate_balanced_accuracy_on_real_target"] >= 0.05
        ),
        "direct_ce_beats_standard": activation["main_mean_ce"] < activation["standard_mean_ce"],
        "direct_ce_beats_control": activation["main_mean_ce"] < activation["control_mean_ce"],
        "direct_windows_beat_standard": activation["main_vs_standard"]["window_net_win_percentage_points"] >= 10.0,
        "direct_windows_beat_control": activation["main_vs_control"]["window_net_win_percentage_points"] >= 10.0,
    }
    failures = [name for name, passed in checks.items() if not bool(passed)]
    return not failures, failures


@torch.no_grad()
def evaluate_quality(models, data, seq_len, device, started):
    starts = np.asarray(data["val_starts"][DIRECT_PROBE_WINDOWS:], dtype=np.int64)
    collected = _collect_regret(models, data, starts, seq_len, device, started)
    windows = collected["windows"]
    arms = {
        "main": {
            "bpc": float(windows["main_nll"].mean() / math.log(2.0)),
            "accuracy": float(windows["main_accuracy"].mean()),
        },
        "control": {
            "bpc": float(windows["control_nll"].mean() / math.log(2.0)),
            "accuracy": float(windows["control_accuracy"].mean()),
        },
        "anchor": {
            "bpc": float(windows["standard_nll"].mean() / math.log(2.0)),
            "accuracy": float(windows["standard_accuracy"].mean()),
        },
    }
    rng = np.random.default_rng(G437.BOOTSTRAP_SEED)
    n = len(starts)
    indices = rng.integers(0, n, size=(G437.BOOTSTRAP_REPS, n))
    comparisons: dict[str, Any] = {}
    for other, key in (("anchor", "standard_nll"), ("control", "control_nll")):
        difference_bpc = (
            windows["main_nll"] - windows[key]
        ) / math.log(2.0)
        bootstrap = difference_bpc[indices].mean(axis=1)
        wins = float(np.mean(difference_bpc < 0))
        losses = float(np.mean(difference_bpc > 0))
        comparisons[other] = {
            "mean_bpc_difference": float(difference_bpc.mean()),
            "bpc_improvement": float(-difference_bpc.mean()),
            "window_net_win_percentage_points": 100.0 * (wins - losses),
            "bootstrap_95_interval": [
                float(np.quantile(bootstrap, 0.025)),
                float(np.quantile(bootstrap, 0.975)),
            ],
        }
    quality_pass = all(
        comparisons[other]["bpc_improvement"] >= 0.01
        and arms["main"]["accuracy"] >= arms[other]["accuracy"]
        and comparisons[other]["window_net_win_percentage_points"] >= 10.0
        and comparisons[other]["bootstrap_95_interval"][1] < 0.0
        for other in ("anchor", "control")
    )
    return {
        "arms": arms,
        "comparisons": comparisons,
        "quality_gate_pass": bool(quality_pass),
        "quality_windows": int(n),
        "causal_regret_diagnostics": {
            key: value for key, value in collected.items() if key != "windows"
        },
    }


def run(self_test: bool):
    algorithm_self_test = regret_algorithm_self_test()
    if not algorithm_self_test["pass"]:
        raise G437.GateError("causal regret algorithm self-test failed")
    originals = {
        "model": G437.JointGLIM,
        "train": G437.train_arm,
        "activation": G437.activation_audit,
        "direct": G460.q3_direct_gate,
        "quality": G437.evaluate_quality,
        "card": G460.CARD,
        "output": G460.OUTPUT,
        "version": G460.CODE_VERSION,
    }
    try:
        G437.JointGLIM = CausalRegretGLIM
        G437.train_arm = train_arm
        G437.activation_audit = activation_audit
        G460.q3_direct_gate = direct_gate
        G437.evaluate_quality = evaluate_quality
        G460.CARD = CARD
        G460.OUTPUT = OUTPUT
        G460.CODE_VERSION = CODE_VERSION
        result = G460.run(self_test)
    finally:
        G437.JointGLIM = originals["model"]
        G437.train_arm = originals["train"]
        G437.activation_audit = originals["activation"]
        G460.q3_direct_gate = originals["direct"]
        G437.evaluate_quality = originals["quality"]
        G460.CARD = originals["card"]
        G460.OUTPUT = originals["output"]
        G460.CODE_VERSION = originals["version"]

    mapping = {
        "GLIM3_460P_SELF_TEST_PASS": "GLIM3_474P_SELF_TEST_PASS",
        "GLIM3_460P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_474P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_460P_QUALITY_FAIL_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_474P_QUALITY_FAIL_CLOSE_CAUSAL_REGRET_LEDGER",
        "GLIM3_460P_NO_SCORE_STOP_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_474P_NO_SCORE_STOP_CLOSE_CAUSAL_REGRET_LEDGER",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    result["regret_algorithm_self_test"] = algorithm_self_test
    if self_test:
        G437.atomic_json(OUTPUT.with_name("glim3_474p_self_test.json"), result)
    if "configuration" in result:
        result["configuration"].update({
            "learned_gate": False,
            "causal_int6_regret_register": True,
            "trust_range": [TRUST_MIN, TRUST_MAX],
            "trust_update": "sign(previous_standard_nll-previous_relation_nll)",
            "hard_path_selection": "relation_if_trust_gt_zero_else_standard",
            "current_or_future_target_used_by_gate": False,
            "matched_control": "evaluation_value_source_batch_roll_with_own_regret",
            "direct_probe_windows": DIRECT_PROBE_WINDOWS,
            "quality_windows": G437.VAL_WINDOWS - DIRECT_PROBE_WINDOWS,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin dim64 Q3 relation attention with a causal signed-int6 past-loss "
            "path selector; no current-target gate input, official 101/PM4/58-66-38, "
            "fully-binary softmax, packed speed, or quality claim before independent validation"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if args.self_test:
        print(result["verdict"])
    elif result["verdict"] == "GLIM3_474P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("인과적 후회장부 1차 품질관문 통과 — 독립검증 필요")
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
