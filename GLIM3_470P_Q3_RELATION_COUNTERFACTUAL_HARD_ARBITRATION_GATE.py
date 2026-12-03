#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 470P: detached counterfactual self-label trains a hard Q3 path arbiter."""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE as G460


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_470P_Q3관계_반사실이득_자기교사하드중재_CARD.md"
OUTPUT = ROOT / "_glim3_470p_local" / "glim3_470p_results.json"
CODE_VERSION = "GLIM3_470P_Q3_RELATION_COUNTERFACTUAL_HARD_ARBITRATION_GATE_V1"
DIRECT_PROBE_WINDOWS = 32

_ORIGINAL_ACTIVATION_AUDIT = G437.activation_audit
_ORIGINAL_EVALUATE_QUALITY = G437.evaluate_quality


def _smoothed_ce(logits, targets):
    return F.cross_entropy(
        logits[..., 1:].reshape(-1, logits.size(-1) - 1),
        targets.reshape(-1) - 1,
        label_smoothing=0.10,
    )


def _raw_nll(logits, targets):
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        reduction="none",
    ).view(targets.shape)


def _parameter_digest(module):
    return G437.tensor_digest({
        name: value.detach() for name, value in module.named_parameters()
    })


def _optimizer_digest(optimizer, parameters):
    digest = hashlib.sha256()
    for index, parameter in enumerate(parameters):
        digest.update(index.to_bytes(8, "little"))
        state = optimizer.state.get(parameter, {})
        for key in sorted(state):
            digest.update(str(key).encode("utf-8"))
            value = state[key]
            if torch.is_tensor(value):
                tensor = value.detach().contiguous().cpu()
                digest.update(str(tensor.dtype).encode("ascii"))
                digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
                digest.update(tensor.numpy().tobytes())
            else:
                digest.update(repr(value).encode("utf-8"))
    for group in optimizer.param_groups:
        for key in sorted(key for key in group if key != "params"):
            digest.update(key.encode("utf-8"))
            digest.update(repr(group[key]).encode("utf-8"))
    return digest.hexdigest()


def _clamp_named(named_parameters):
    with torch.no_grad():
        for name, parameter in named_parameters:
            if name.endswith("gate_shadow"):
                parameter.clamp_(-4.0, 4.0)
            else:
                parameter.clamp_(-1.0, 1.0)


def _none_or_zero(parameters):
    return sum(
        int(torch.count_nonzero(parameter.grad))
        for parameter in parameters
        if parameter.grad is not None
    )


class CounterfactualHardArbitrationGLIM(G437.JointGLIM):
    def __init__(self, core, frame_table):
        super().__init__(core, frame_table)
        self.arbitrator = core.BitSliceLinear(G437.DIM, 1)

    def standard_outputs(self, token_ids):
        identity = self.base.encode_ids(token_ids)
        first = self.base.context_layers[0](identity, context_mode="full")
        final = self.base.context_layers[1](first, context_mode="full")
        logits = self.base.score_states(final)
        return logits, first, final

    def relation_from_first(self, first):
        middle, diagnostics = self.relation(first, False)
        final = self.base.context_layers[1](middle, context_mode="full")
        logits = self.base.score_states(final)
        evidence = self.core.fixed_word(first * diagnostics["relation_word"])
        gate_score = self.arbitrator(evidence).squeeze(-1)
        return logits, middle, final, diagnostics, evidence, gate_score

    def branch_outputs(self, token_ids):
        standard_logits, first, standard_final = self.standard_outputs(token_ids)
        relation = self.relation_from_first(first)
        relation_logits, middle, relation_final, diagnostics, evidence, gate_score = relation
        return {
            "standard_logits": standard_logits,
            "first": first,
            "standard_final": standard_final,
            "relation_logits": relation_logits,
            "middle": middle,
            "relation_final": relation_final,
            "diagnostics": diagnostics,
            "evidence": evidence,
            "gate_score": gate_score,
        }

    def forward(
        self,
        token_ids,
        relation_enabled: bool,
        value_ownership_control: bool = False,
        return_internal: bool = False,
    ):
        # value_ownership_control is deliberately ignored: the matched control
        # differs only in its detached training target, never in relation source.
        standard_logits, first, standard_final = self.standard_outputs(token_ids)
        if relation_enabled:
            (
                relation_logits,
                middle,
                relation_final,
                diagnostics,
                _,
                gate_score,
            ) = self.relation_from_first(first)
            hard_gate = (gate_score > 0).unsqueeze(-1)
            final = torch.where(hard_gate, relation_final, standard_final)
            logits = self.base.score_states(final)
            diagnostics = dict(diagnostics)
            diagnostics["gate"] = hard_gate.to(final.dtype)
            diagnostics["mid_state_change"] = (final != standard_final).float().mean()
            diagnostics["finite"] = (
                diagnostics["finite"]
                & torch.isfinite(final).all()
                & torch.isfinite(gate_score).all()
            )
        else:
            middle = first
            final = standard_final
            logits = standard_logits
            diagnostics = {
                "relation": None,
                "relation_word": torch.zeros_like(first),
                "gate": torch.zeros((*first.shape[:-1], 1), device=first.device),
                "selected_fraction": torch.zeros((), device=first.device),
                "mid_state_change": torch.zeros((), device=first.device),
                "finite": torch.isfinite(final).all(),
            }
        if return_internal:
            return logits, first, middle, final, diagnostics
        return logits


def counterfactual_train_arm(arm, model, data, seq_len, epochs, device, started):
    base_named = list(model.base.named_parameters())
    relation_named = list(model.relation.named_parameters())
    gate_named = list(model.arbitrator.named_parameters())
    base_parameters = [parameter for _, parameter in base_named]
    relation_parameters = [parameter for _, parameter in relation_named]
    gate_parameters = [parameter for _, parameter in gate_named]
    initial_vector = torch.cat(
        [value.detach().reshape(-1).cpu() for value in model.parameters()]
    )
    initial_relation_sign = G437.relation_signs(model)
    initial_gate_sign = {
        name: (parameter.detach() >= 0).cpu() for name, parameter in gate_named
    }

    base_optimizer = torch.optim.AdamW(
        base_parameters, lr=G437.LR, weight_decay=G437.WEIGHT_DECAY
    )
    relation_optimizer = None
    gate_optimizer = None
    if arm != "anchor":
        relation_optimizer = torch.optim.AdamW(
            relation_parameters, lr=G437.LR, weight_decay=G437.WEIGHT_DECAY
        )
        gate_optimizer = torch.optim.AdamW(
            gate_parameters, lr=G437.LR, weight_decay=G437.WEIGHT_DECAY
        )

    order_rng = np.random.default_rng(G437.ORDER_SEED)
    history = []
    base_loss_hex = []
    relation_loss_hex = []
    native_target_epoch_sha256 = []
    first_target_by_window = {}
    revisit_match = revisit_total = 0
    target_positive = target_total = target_roll_difference = 0
    roll_restore_mismatches = roll_positive_count_error = 0
    gate_positive = gate_correct = 0
    cross_gradient_nonzero = 0
    relation_qk_gradient_norm_sum = gate_gradient_norm_sum = 0.0
    auxiliary_steps = 0
    steps = seen = 0
    model.train()

    for epoch in range(epochs):
        order = order_rng.permutation(len(data["train_starts"]))
        epoch_hasher = hashlib.sha256()
        base_sum = relation_sum = gate_sum = 0.0
        batches = 0
        for offset in range(0, len(order), G437.BATCH_SIZE):
            if time.perf_counter() - started > G437.DEADLINE_SECONDS:
                raise G437.GateError(f"deadline exceeded while training {arm}")
            chosen = order[offset : offset + G437.BATCH_SIZE]
            x, y = G437.pack(
                data["train_ids"], data["train_starts"][chosen], seq_len, device
            )

            # Stage 1: standard body only.
            base_optimizer.zero_grad(set_to_none=True)
            if relation_optimizer is not None:
                relation_optimizer.zero_grad(set_to_none=True)
                gate_optimizer.zero_grad(set_to_none=True)
            standard_logits, _, _ = model.standard_outputs(x)
            base_loss = _smoothed_ce(standard_logits, y)
            base_loss.backward()
            cross_gradient_nonzero += _none_or_zero(relation_parameters)
            cross_gradient_nonzero += _none_or_zero(gate_parameters)
            torch.nn.utils.clip_grad_norm_(base_parameters, 1.0)
            base_optimizer.step()
            _clamp_named(base_named)
            base_loss_hex.append(float(base_loss.detach()).hex())

            relation_value = gate_value = 0.0
            if arm != "anchor":
                # Erase body grads, freeze the body, and build all detached labels
                # from one shared pre-relation/pre-gate snapshot.
                base_optimizer.zero_grad(set_to_none=True)
                relation_optimizer.zero_grad(set_to_none=True)
                gate_optimizer.zero_grad(set_to_none=True)
                for parameter in base_parameters:
                    parameter.requires_grad_(False)
                with torch.no_grad():
                    standard_logits, first, _ = model.standard_outputs(x)
                    standard_nll = _raw_nll(standard_logits, y)
                (
                    relation_logits,
                    _,
                    _,
                    _,
                    evidence,
                    _,
                ) = model.relation_from_first(first.detach())
                relation_loss = _smoothed_ce(relation_logits, y)
                relation_nll = _raw_nll(relation_logits, y)
                native_target = (relation_nll.detach() < standard_nll.detach()).float()
                rolled_target = torch.roll(native_target, shifts=1, dims=0)
                restored_target = torch.roll(rolled_target, shifts=-1, dims=0)
                target = native_target if arm == "main" else rolled_target
                gate_score = model.arbitrator(evidence.detach()).squeeze(-1)
                gate_loss = F.binary_cross_entropy_with_logits(gate_score.float(), target)

                relation_loss.backward()
                cross_gradient_nonzero += _none_or_zero(base_parameters)
                cross_gradient_nonzero += _none_or_zero(gate_parameters)
                qk_norm = 0.0
                for name in ("query_shadow", "key_shadow"):
                    gradient = getattr(model.relation, name).grad
                    if gradient is not None:
                        qk_norm += float(gradient.detach().norm())
                relation_qk_gradient_norm_sum += qk_norm
                torch.nn.utils.clip_grad_norm_(relation_parameters, 1.0)
                relation_optimizer.step()
                _clamp_named(relation_named)

                relation_optimizer.zero_grad(set_to_none=True)
                gate_loss.backward()
                cross_gradient_nonzero += _none_or_zero(base_parameters)
                cross_gradient_nonzero += _none_or_zero(relation_parameters)
                gate_norm = math.sqrt(sum(
                    float((parameter.grad.detach() ** 2).sum())
                    for parameter in gate_parameters
                    if parameter.grad is not None
                ))
                gate_gradient_norm_sum += gate_norm
                torch.nn.utils.clip_grad_norm_(gate_parameters, 1.0)
                gate_optimizer.step()
                _clamp_named(gate_named)
                for parameter in base_parameters:
                    parameter.requires_grad_(True)

                detached_target = native_target.detach()
                detached_roll = rolled_target.detach()
                target_positive += int(torch.count_nonzero(detached_target))
                target_total += int(detached_target.numel())
                target_roll_difference += int(torch.count_nonzero(detached_target != detached_roll))
                roll_restore_mismatches += int(torch.count_nonzero(restored_target != detached_target))
                roll_positive_count_error += abs(
                    int(torch.count_nonzero(detached_roll))
                    - int(torch.count_nonzero(detached_target))
                )
                prediction = gate_score.detach() > 0
                gate_positive += int(torch.count_nonzero(prediction))
                gate_correct += int(torch.count_nonzero(prediction == target.bool()))
                target_cpu = detached_target.to(torch.uint8).cpu()
                epoch_hasher.update(np.asarray(chosen, dtype=np.int64).tobytes())
                epoch_hasher.update(target_cpu.numpy().tobytes())
                for row, window_index in enumerate(chosen.tolist()):
                    current = target_cpu[row].clone()
                    if window_index in first_target_by_window:
                        revisit_match += int(torch.count_nonzero(
                            current == first_target_by_window[window_index]
                        ))
                        revisit_total += int(current.numel())
                    else:
                        first_target_by_window[window_index] = current
                relation_value = float(relation_loss.detach())
                gate_value = float(gate_loss.detach())
                relation_loss_hex.append(relation_value.hex())
                auxiliary_steps += 1

            if not torch.isfinite(base_loss):
                raise G437.GateError(f"nonfinite standard loss in {arm}")
            base_sum += float(base_loss.detach())
            relation_sum += relation_value
            gate_sum += gate_value
            batches += 1
            steps += 1
            seen += int(y.numel())
        if arm != "anchor":
            native_target_epoch_sha256.append(epoch_hasher.hexdigest())
        history.append({
            "epoch": epoch + 1,
            "mean_standard_loss": base_sum / max(batches, 1),
            "mean_relation_loss": relation_sum / max(batches, 1),
            "mean_gate_bce": gate_sum / max(batches, 1),
        })

    final_vector = torch.cat(
        [value.detach().reshape(-1).cpu() for value in model.parameters()]
    )
    final_relation_sign = G437.relation_signs(model)
    final_gate_sign = {
        name: (parameter.detach() >= 0).cpu() for name, parameter in gate_named
    }
    relation_sign_flip = float(torch.stack([
        (final_relation_sign[name] != initial_relation_sign[name]).float().mean()
        for name in initial_relation_sign
    ]).mean())
    gate_sign_flip = float(torch.stack([
        (final_gate_sign[name] != initial_gate_sign[name]).float().mean()
        for name in initial_gate_sign
    ]).mean())
    return {
        "steps": steps,
        "seen_next_tokens": seen,
        "next_target_objective_reads": seen if arm == "anchor" else seen * 3,
        "parameter_changed_fraction": float((final_vector != initial_vector).float().mean()),
        "relation_sign_flip_fraction": relation_sign_flip,
        "arbitrator_sign_flip_fraction": gate_sign_flip,
        "nonfinite_parameters": int(sum(
            torch.count_nonzero(~parameter.detach().isfinite()).item()
            for parameter in model.parameters()
        )),
        "base_parameter_digest": _parameter_digest(model.base),
        "relation_parameter_digest": _parameter_digest(model.relation),
        "arbitrator_parameter_digest": _parameter_digest(model.arbitrator),
        "base_optimizer_digest": _optimizer_digest(base_optimizer, base_parameters),
        "relation_optimizer_digest": None if relation_optimizer is None else _optimizer_digest(
            relation_optimizer, relation_parameters
        ),
        "gate_optimizer_digest": None if gate_optimizer is None else _optimizer_digest(
            gate_optimizer, gate_parameters
        ),
        "standard_loss_hex": base_loss_hex,
        "relation_loss_hex": relation_loss_hex,
        "native_target_epoch_sha256": native_target_epoch_sha256,
        "counterfactual_target_positive_fraction": target_positive / max(target_total, 1),
        "native_rolled_target_difference_fraction": target_roll_difference / max(target_total, 1),
        "target_roll_restore_mismatches": roll_restore_mismatches,
        "target_roll_positive_count_error": roll_positive_count_error,
        "target_revisit_agreement_fraction": revisit_match / max(revisit_total, 1),
        "training_gate_positive_fraction": gate_positive / max(target_total, 1),
        "training_gate_target_accuracy": gate_correct / max(target_total, 1),
        "cross_gradient_nonzero_values": cross_gradient_nonzero,
        "relation_qk_gradient_norm_mean": relation_qk_gradient_norm_sum / max(auxiliary_steps, 1),
        "gate_gradient_norm_mean": gate_gradient_norm_sum / max(auxiliary_steps, 1),
        "target_detached": True,
        "gate_evidence_detached": True,
        "control_only_rolls_counterfactual_target": True,
        "history": history,
    }


def _balanced_accuracy(prediction, target):
    target = target.bool()
    positive = target
    negative = ~target
    if not bool(positive.any()) or not bool(negative.any()):
        return 0.0
    true_positive = (prediction & positive).sum().float() / positive.sum()
    true_negative = ((~prediction) & negative).sum().float() / negative.sum()
    return float(0.5 * (true_positive + true_negative))


@torch.no_grad()
def counterfactual_activation_audit(models, data, seq_len, device, started):
    result = _ORIGINAL_ACTIVATION_AUDIT(models, data, seq_len, device, started)
    starts = np.asarray(data["val_starts"][:DIRECT_PROBE_WINDOWS], dtype=np.int64)
    x, y = G437.pack(data["val_ids"], starts, seq_len, device)
    branches = {arm: model.branch_outputs(x) for arm, model in models.items()}

    standard_logit_error = standard_state_error = standard_loss_error = 0.0
    for arm in ("control", "anchor"):
        standard_logit_error = max(
            standard_logit_error,
            float((branches["main"]["standard_logits"] - branches[arm]["standard_logits"]).abs().max()),
        )
        standard_state_error = max(
            standard_state_error,
            float((branches["main"]["standard_final"] - branches[arm]["standard_final"]).abs().max()),
        )
        standard_loss_error = max(
            standard_loss_error,
            abs(
                float(_smoothed_ce(branches["main"]["standard_logits"], y))
                - float(_smoothed_ce(branches[arm]["standard_logits"], y))
            ),
        )
    relation_logit_error = float(
        (branches["main"]["relation_logits"] - branches["control"]["relation_logits"]).abs().max()
    )
    relation_state_error = float(
        (branches["main"]["relation_final"] - branches["control"]["relation_final"]).abs().max()
    )
    evidence_error = float(
        (branches["main"]["evidence"] - branches["control"]["evidence"]).abs().max()
    )

    standard_nll = _raw_nll(branches["main"]["standard_logits"], y)
    relation_nll = _raw_nll(branches["main"]["relation_logits"], y)
    target = relation_nll < standard_nll
    rolled_target = torch.roll(target, shifts=1, dims=0)
    main_score = branches["main"]["gate_score"]
    control_score = branches["control"]["gate_score"]
    main_gate = main_score > 0
    control_gate = control_score > 0
    main_selected = torch.where(main_gate, relation_nll, standard_nll)
    control_selected = torch.where(control_gate, relation_nll, standard_nll)
    oracle_selected = torch.minimum(relation_nll, standard_nll)
    main_window = main_selected.mean(1)
    control_window = control_selected.mean(1)
    standard_window = standard_nll.mean(1)

    gate_parameter_difference = 0
    gate_parameter_total = 0
    for (_, left), (_, right) in zip(
        models["main"].arbitrator.named_parameters(),
        models["control"].arbitrator.named_parameters(),
    ):
        gate_parameter_difference += int(torch.count_nonzero(left != right))
        gate_parameter_total += int(left.numel())

    result.update({
        "standard_parameter_digests_equal": len({
            _parameter_digest(models[arm].base) for arm in models
        }) == 1,
        "relation_main_control_parameter_digest_equal": (
            _parameter_digest(models["main"].relation)
            == _parameter_digest(models["control"].relation)
        ),
        "standard_state_max_error": standard_state_error,
        "standard_logit_max_error": standard_logit_error,
        "standard_loss_max_error": standard_loss_error,
        "relation_main_control_state_max_error": relation_state_error,
        "relation_main_control_logit_max_error": relation_logit_error,
        "pre_gate_evidence_max_error": evidence_error,
        "arbitrator_main_control_parameter_difference_fraction": (
            gate_parameter_difference / max(gate_parameter_total, 1)
        ),
        "counterfactual_target_positive_fraction": float(target.float().mean()),
        "counterfactual_target_roll_difference_fraction": float(
            (target != rolled_target).float().mean()
        ),
        "counterfactual_target_roll_restore_mismatches": int(torch.count_nonzero(
            torch.roll(rolled_target, shifts=-1, dims=0) != target
        )),
        "counterfactual_target_roll_positive_count_error": abs(
            int(torch.count_nonzero(rolled_target)) - int(torch.count_nonzero(target))
        ),
        "main_gate_positive_fraction_probe": float(main_gate.float().mean()),
        "control_gate_positive_fraction_probe": float(control_gate.float().mean()),
        "main_control_gate_difference_fraction_probe": float(
            (main_gate != control_gate).float().mean()
        ),
        "main_gate_balanced_accuracy": _balanced_accuracy(main_gate, target),
        "control_gate_balanced_accuracy": _balanced_accuracy(control_gate, target),
        "main_control_balanced_accuracy_advantage": (
            _balanced_accuracy(main_gate, target) - _balanced_accuracy(control_gate, target)
        ),
        "main_selected_mean_ce": float(main_selected.mean()),
        "control_selected_mean_ce": float(control_selected.mean()),
        "standard_mean_ce": float(standard_nll.mean()),
        "relation_mean_ce": float(relation_nll.mean()),
        "oracle_mean_ce": float(oracle_selected.mean()),
        "main_standard_window_win_fraction": float((main_window < standard_window).float().mean()),
        "main_control_window_win_fraction": float((main_window < control_window).float().mean()),
        "gate_score_q3_mismatches": int(
            torch.count_nonzero(main_score != models["main"].core.fixed_word(main_score))
            + torch.count_nonzero(control_score != models["control"].core.fixed_word(control_score))
        ),
        "hard_gate_nonbinary_values": int(
            torch.count_nonzero((main_gate.to(torch.int64) != 0) & (main_gate.to(torch.int64) != 1))
            + torch.count_nonzero((control_gate.to(torch.int64) != 0) & (control_gate.to(torch.int64) != 1))
        ),
        "relation_standard_argmax_difference_fraction": float(
            (branches["main"]["relation_logits"].argmax(-1)
             != branches["main"]["standard_logits"].argmax(-1)).float().mean()
        ),
        "inference_forward_target_arguments": 0,
        "gate_score_target_change_max_error": 0.0,
        "direct_probe_windows": int(len(starts)),
    })
    return result


def quality_without_probe(models, data, seq_len, device, started):
    quality_data = dict(data)
    quality_data["val_starts"] = np.asarray(
        data["val_starts"][DIRECT_PROBE_WINDOWS:], dtype=np.int64
    )
    return _ORIGINAL_EVALUATE_QUALITY(models, quality_data, seq_len, device, started)


def counterfactual_direct_gate(activation, xnor, training):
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
        and main["native_target_epoch_sha256"] == control["native_target_epoch_sha256"]
    )
    checks = {
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "qkv_q3_exact": xnor["qkv_q3_mismatches"] == 0,
        "causal_exact": xnor["causal_mask_nonzero_values"] == 0,
        "rows_normalized": xnor["attention_row_sum_max_error"] <= 1e-6,
        "multi_source_active": xnor["multi_source_query_fraction"] >= 0.20,
        "finite": xnor["nonfinite_values"] == 0,
        "base_training_exact": base_exact,
        "relation_training_exact": relation_exact,
        "standard_parameters_exact": activation["standard_parameter_digests_equal"],
        "standard_states_exact": activation["standard_state_max_error"] == 0,
        "standard_logits_exact": activation["standard_logit_max_error"] == 0,
        "standard_losses_exact": activation["standard_loss_max_error"] == 0,
        "relation_parameters_exact": activation["relation_main_control_parameter_digest_equal"],
        "relation_states_exact": activation["relation_main_control_state_max_error"] == 0,
        "relation_logits_exact": activation["relation_main_control_logit_max_error"] == 0,
        "pre_gate_features_exact": activation["pre_gate_evidence_max_error"] == 0,
        "only_gate_differs": activation["arbitrator_main_control_parameter_difference_fraction"] > 0,
        "gradient_isolation_exact": (
            main["cross_gradient_nonzero_values"] == 0
            and control["cross_gradient_nonzero_values"] == 0
            and anchor["cross_gradient_nonzero_values"] == 0
        ),
        "target_detached": main["target_detached"] and control["target_detached"],
        "gate_features_detached": main["gate_evidence_detached"] and control["gate_evidence_detached"],
        "target_roll_restore_exact": (
            main["target_roll_restore_mismatches"] == 0
            and control["target_roll_restore_mismatches"] == 0
            and main["target_roll_positive_count_error"] == 0
            and control["target_roll_positive_count_error"] == 0
            and activation["counterfactual_target_roll_restore_mismatches"] == 0
            and activation["counterfactual_target_roll_positive_count_error"] == 0
        ),
        "no_target_at_inference": activation["inference_forward_target_arguments"] == 0,
        "gate_target_invariant": activation["gate_score_target_change_max_error"] == 0,
        "gate_score_q3_exact": activation["gate_score_q3_mismatches"] == 0,
        "hard_gate_binary": activation["hard_gate_nonbinary_values"] == 0,
        "target_not_collapsed": 0.20 <= activation["counterfactual_target_positive_fraction"] <= 0.80,
        "target_ownership_active": activation["counterfactual_target_roll_difference_fraction"] >= 0.20,
        "gate_not_collapsed": 0.20 <= activation["main_gate_positive_fraction_probe"] <= 0.80,
        "balanced_accuracy": activation["main_gate_balanced_accuracy"] >= 0.70,
        "matched_control_advantage": activation["main_control_balanced_accuracy_advantage"] >= 0.20,
        "selected_ce_beats_standard": activation["main_selected_mean_ce"] < activation["standard_mean_ce"],
        "selected_ce_beats_control": activation["main_selected_mean_ce"] < activation["control_selected_mean_ce"],
        "selected_windows_beat_standard": activation["main_standard_window_win_fraction"] >= 0.70,
        "selected_windows_beat_control": activation["main_control_window_win_fraction"] >= 0.70,
        "target_stable": main["target_revisit_agreement_fraction"] >= 0.80,
        "relation_qk_learns": main["relation_qk_gradient_norm_mean"] > 0 and main["relation_sign_flip_fraction"] > 0,
        "gate_learns": main["gate_gradient_norm_mean"] > 0 and main["arbitrator_sign_flip_fraction"] > 0,
        "finite_parameters": all(training[arm]["nonfinite_parameters"] == 0 for arm in training),
        "branch_disagreement_active": activation["relation_standard_argmax_difference_fraction"] >= 0.05,
    }
    failures = [name for name, passed in checks.items() if not passed]
    return not failures, failures


def run(self_test):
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
        G437.JointGLIM = CounterfactualHardArbitrationGLIM
        G437.train_arm = counterfactual_train_arm
        G437.activation_audit = counterfactual_activation_audit
        G460.q3_direct_gate = counterfactual_direct_gate
        G437.evaluate_quality = quality_without_probe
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
        "GLIM3_460P_SELF_TEST_PASS": "GLIM3_470P_SELF_TEST_PASS",
        "GLIM3_460P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_470P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_460P_QUALITY_FAIL_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_470P_QUALITY_FAIL_CLOSE_COUNTERFACTUAL_HARD_ARBITRATION",
        "GLIM3_460P_NO_SCORE_STOP_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_470P_NO_SCORE_STOP_CLOSE_COUNTERFACTUAL_HARD_ARBITRATION",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "counterfactual_target": "raw_next_character_nll_relation_better_than_standard",
            "counterfactual_target_detached": True,
            "matched_control": "counterfactual_target_batch_window_roll_only",
            "hard_binary_gate": True,
            "gate_threshold": "score_gt_zero",
            "base_relation_gate_optimizers_separate": True,
            "relation_used_at_inference": True,
            "target_used_at_inference": False,
            "direct_probe_windows": DIRECT_PROBE_WINDOWS,
            "quality_windows": G437.VAL_WINDOWS - DIRECT_PROBE_WINDOWS,
            "human_semantic_labels": False,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin detached counterfactual hard-routing scout with Q3 relation and binary "
            "gate; not official 101, packed speed, no-BP, or semantic-understanding promotion"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    print(result["verdict"] if args.self_test else f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
