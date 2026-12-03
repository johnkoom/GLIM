#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 469P: Q3 relation filters only first-state standard credit by sign intersection."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE as G460
import GLIM3_466P_Q3_RELATION_EQUAL_AUXILIARY_LEARNING_GATE as G466


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_469P_Q3관계_첫상태신용교집합_CARD.md"
OUTPUT = ROOT / "_glim3_469p_local" / "glim3_469p_results.json"
CODE_VERSION = "GLIM3_469P_Q3_RELATION_FIRST_STATE_CREDIT_INTERSECTION_GATE_V1"
DIRECT_PROBE_PAIRS = 32

_ORIGINAL_Q3_AUDIT = G460.q3_bitslice_audit
_ORIGINAL_EVALUATE_QUALITY = G437.evaluate_quality


def _token_ce(logits, targets, reduction="mean"):
    return F.cross_entropy(
        logits[..., 1:].reshape(-1, logits.size(-1) - 1),
        targets.reshape(-1) - 1,
        reduction=reduction,
        label_smoothing=0.10,
    )


def _window_ce(logits, targets):
    values = _token_ce(logits, targets, reduction="none")
    return values.view(targets.shape).mean(1)


def _probe_starts(data, seq_len, count=DIRECT_PROBE_PAIRS):
    starts = np.asarray(data["val_starts"], dtype=np.int64)
    limit = len(data["val_ids"]) - 2 * (seq_len + 1)
    eligible = starts[starts <= limit]
    return eligible[: min(count, len(eligible))]


def _clip_separately(model):
    base_parameters = [
        parameter for parameter in model.base.parameters() if parameter.grad is not None
    ]
    relation_parameters = [
        parameter for parameter in model.relation.parameters() if parameter.grad is not None
    ]
    if base_parameters:
        torch.nn.utils.clip_grad_norm_(base_parameters, 1.0)
    if relation_parameters:
        torch.nn.utils.clip_grad_norm_(relation_parameters, 1.0)


def intersection_train_arm(arm, model, data, seq_len, epochs, device, started):
    initial_vector = torch.cat(
        [value.detach().reshape(-1).cpu() for value in model.parameters()]
    )
    initial_sign = G437.relation_signs(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=G437.LR, weight_decay=G437.WEIGHT_DECAY
    )
    order_rng = np.random.default_rng(G437.ORDER_SEED)
    history = []
    steps = seen = 0
    mask_count = mask_total = mask_difference = 0
    owner_square_sum = owner_count = 0.0
    hook_input_error_max = hook_output_error_max = 0.0
    roll_restore_error_max = roll_norm_error_max = 0.0
    roll_sign_count_error_max = 0
    qk_gradient_norm_sum = 0.0
    qk_gradient_steps = 0
    model.train()
    for epoch in range(epochs):
        order = order_rng.permutation(len(data["train_starts"]))
        base_sum = real_sum = shuffle_sum = 0.0
        batches = 0
        for offset in range(0, len(order), G437.BATCH_SIZE):
            if time.perf_counter() - started > G437.DEADLINE_SECONDS:
                raise G437.GateError(f"deadline exceeded while training {arm}")
            chosen = order[offset : offset + G437.BATCH_SIZE]
            x, y = G437.pack(
                data["train_ids"], data["train_starts"][chosen], seq_len, device
            )
            optimizer.zero_grad(set_to_none=True)
            logits, first, _ = model._standard(x)
            base_loss = _token_ce(logits, y)

            if arm == "anchor":
                base_loss.backward()
                _clip_separately(model)
                real_value = shuffle_value = 0.0
            else:
                probe = first.detach().requires_grad_(True)
                real_logits, _, _ = model._relation_prediction(probe, False)
                shuffle_logits, _, _ = model._relation_prediction(probe, True)
                real_loss = _token_ce(real_logits, y)
                shuffle_loss = _token_ce(shuffle_logits, y)
                owner_loss = real_loss - shuffle_loss

                base_gradient = torch.autograd.grad(
                    base_loss, first, retain_graph=True
                )[0].detach()
                owner_gradient = torch.autograd.grad(
                    owner_loss, probe, retain_graph=True
                )[0].detach()
                rolled_owner = torch.roll(owner_gradient, shifts=1, dims=0)
                restored_owner = torch.roll(rolled_owner, shifts=-1, dims=0)
                roll_restore_error_max = max(
                    roll_restore_error_max,
                    float((restored_owner - owner_gradient).abs().max()),
                )
                roll_norm_error_max = max(
                    roll_norm_error_max,
                    abs(float(rolled_owner.norm()) - float(owner_gradient.norm())),
                )
                sign_error = max(
                    abs(
                        int(torch.count_nonzero(rolled_owner > 0))
                        - int(torch.count_nonzero(owner_gradient > 0))
                    ),
                    abs(
                        int(torch.count_nonzero(rolled_owner < 0))
                        - int(torch.count_nonzero(owner_gradient < 0))
                    ),
                )
                roll_sign_count_error_max = max(roll_sign_count_error_max, sign_error)

                native_mask = base_gradient * owner_gradient > 0
                rolled_mask = base_gradient * rolled_owner > 0
                chosen_mask = native_mask if arm == "main" else rolled_mask
                expected = base_gradient * chosen_mask.to(base_gradient.dtype)
                captured = {}

                def submit_credit(gradient):
                    captured["incoming"] = gradient.detach().clone()
                    submitted = gradient * chosen_mask.to(gradient.dtype)
                    captured["submitted"] = submitted.detach().clone()
                    return submitted

                handle = first.register_hook(submit_credit)
                first.retain_grad()
                base_loss.backward()
                handle.remove()
                if "incoming" not in captured or "submitted" not in captured:
                    raise G437.GateError("first-state credit hook did not fire")
                hook_input_error_max = max(
                    hook_input_error_max,
                    float((captured["incoming"] - base_gradient).abs().max()),
                )
                hook_output_error_max = max(
                    hook_output_error_max,
                    float((captured["submitted"] - expected).abs().max()),
                    float((first.grad.detach() - expected).abs().max()),
                )

                # The body sees only masked standard CE.  The Q3 relation head learns
                # real-source next-character CE; the contrast is never minimized directly.
                real_loss.backward()
                qk_norm = 0.0
                for name in ("query_shadow", "key_shadow"):
                    gradient = getattr(model.relation, name).grad
                    if gradient is not None:
                        qk_norm += float(gradient.detach().norm())
                qk_gradient_norm_sum += qk_norm
                qk_gradient_steps += 1
                _clip_separately(model)

                mask_count += int(torch.count_nonzero(native_mask))
                mask_total += int(native_mask.numel())
                mask_difference += int(torch.count_nonzero(native_mask != rolled_mask))
                owner_square_sum += float((owner_gradient * owner_gradient).sum())
                owner_count += float(owner_gradient.numel())
                real_value = float(real_loss.detach())
                shuffle_value = float(shuffle_loss.detach())

            if not torch.isfinite(base_loss):
                raise G437.GateError(f"nonfinite base loss in {arm}")
            optimizer.step()
            G437.clamp_latents(model)
            base_sum += float(base_loss.detach())
            real_sum += real_value
            shuffle_sum += shuffle_value
            batches += 1
            steps += 1
            seen += int(y.numel())
        history.append({
            "epoch": epoch + 1,
            "mean_base_loss": base_sum / max(batches, 1),
            "mean_real_relation_loss": real_sum / max(batches, 1),
            "mean_shuffle_relation_loss": shuffle_sum / max(batches, 1),
            "mean_ownership_margin": (shuffle_sum - real_sum) / max(batches, 1),
        })

    final_vector = torch.cat(
        [value.detach().reshape(-1).cpu() for value in model.parameters()]
    )
    final_sign = G437.relation_signs(model)
    return {
        "steps": steps,
        "seen_next_tokens": seen,
        "parameter_changed_fraction": float((final_vector != initial_vector).float().mean()),
        "relation_sign_flip_fraction": float(torch.stack([
            (final_sign[name] != initial_sign[name]).float().mean()
            for name in initial_sign
        ]).mean()),
        "nonfinite_parameters": int(sum(
            torch.count_nonzero(~parameter.detach().isfinite()).item()
            for parameter in model.parameters()
        )),
        "standard_token_weight_mean": 1.0,
        "relation_gradient_added_to_body": False,
        "relation_training_objective": "real_source_relation_ce_only",
        "native_mask_density": mask_count / max(mask_total, 1),
        "native_rolled_mask_difference_fraction": mask_difference / max(mask_total, 1),
        "owner_gradient_rms": math.sqrt(owner_square_sum / max(owner_count, 1.0)),
        "owner_gradient_finite": math.isfinite(owner_square_sum),
        "hook_input_max_error": hook_input_error_max,
        "hook_output_max_error": hook_output_error_max,
        "roll_restore_max_error": roll_restore_error_max,
        "roll_norm_max_error": roll_norm_error_max,
        "roll_sign_count_max_error": roll_sign_count_error_max,
        "qk_gradient_norm_mean": qk_gradient_norm_sum / max(qk_gradient_steps, 1),
        "history": history,
    }


def intersection_audit(model, data, seq_len, device):
    result = _ORIGINAL_Q3_AUDIT(model, data, seq_len, device)
    model.eval()
    starts = _probe_starts(data, seq_len)
    if len(starts) == 0:
        raise G437.GateError("no eligible direct-probe windows")

    x_mode, _ = G437.pack(data["val_ids"], starts[: min(2, len(starts))], seq_len, device)
    with torch.no_grad():
        main_mode = model(x_mode, True, False, True)
        rolled_mode = model(x_mode, True, True, True)
        standard_mode = model(x_mode, False, False, True)
        result.update({
            "standard_forward_final_mode_mismatches": int(
                torch.count_nonzero(main_mode[3] != standard_mode[3])
                + torch.count_nonzero(rolled_mode[3] != standard_mode[3])
            ),
            "standard_forward_logit_mode_mismatches": int(
                torch.count_nonzero(main_mode[0] != standard_mode[0])
                + torch.count_nonzero(rolled_mode[0] != standard_mode[0])
            ),
        })

    with torch.enable_grad():
        next_starts = starts + (seq_len + 1)
        x_a, y_a = G437.pack(data["val_ids"], starts, seq_len, device)
        x_b, y_b = G437.pack(data["val_ids"], next_starts, seq_len, device)
        logits_a, first_a, _ = model._standard(x_a)
        loss_a = _window_ce(logits_a, y_a).mean()
        gradient_a = torch.autograd.grad(loss_a, first_a)[0].detach()

        probe = first_a.detach().requires_grad_(True)
        real_logits, _, _ = model._relation_prediction(probe, False)
        shuffle_logits, _, _ = model._relation_prediction(probe, True)
        owner_loss = _window_ce(real_logits, y_a).mean() - _window_ce(
            shuffle_logits, y_a
        ).mean()
        owner_gradient = torch.autograd.grad(owner_loss, probe)[0].detach()
        rolled_owner = torch.roll(owner_gradient, shifts=1, dims=0)
        native_mask = gradient_a * owner_gradient > 0
        rolled_mask = gradient_a * rolled_owner > 0

        logits_b, first_b, _ = model._standard(x_b)
        loss_b = _window_ce(logits_b, y_b).mean()
        gradient_b = torch.autograd.grad(loss_b, first_b)[0].detach()
        native_scores = (native_mask * gradient_a * gradient_b).sum(dim=(1, 2))
        rolled_scores = (rolled_mask * gradient_a * gradient_b).sum(dim=(1, 2))
        result.update({
            "direct_probe_pairs": int(len(starts)),
            "direct_probe_native_win_fraction": float(
                (native_scores > rolled_scores).float().mean()
            ),
            "direct_probe_tie_fraction": float(
                (native_scores == rolled_scores).float().mean()
            ),
            "direct_probe_native_mask_density": float(native_mask.float().mean()),
            "direct_probe_native_rolled_mask_difference_fraction": float(
                (native_mask != rolled_mask).float().mean()
            ),
        })
    model.zero_grad(set_to_none=True)
    return result


def quality_without_probe(models, data, seq_len, device, started):
    probe = _probe_starts(data, seq_len)
    probe_set = set(probe.tolist())
    quality_data = dict(data)
    quality_data["val_starts"] = np.asarray(
        [start for start in data["val_starts"] if start not in probe_set],
        dtype=np.int64,
    )
    if len(quality_data["val_starts"]) != len(data["val_starts"]) - len(probe):
        raise G437.GateError("direct-probe exclusion mismatch")
    return _ORIGINAL_EVALUATE_QUALITY(models, quality_data, seq_len, device, started)


def intersection_direct_gate(activation, xnor, training):
    main = training["main"]
    first_relation = main["history"][0]["mean_real_relation_loss"]
    last_relation = main["history"][-1]["mean_real_relation_loss"]
    last_margin = main["history"][-1]["mean_ownership_margin"]
    checks = {
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "qkv_q3_exact": xnor["qkv_q3_mismatches"] == 0,
        "causal_exact": xnor["causal_mask_nonzero_values"] == 0,
        "rows_normalized": xnor["attention_row_sum_max_error"] <= 1e-6,
        "multi_source_active": xnor["multi_source_query_fraction"] >= 0.20,
        "finite": xnor["nonfinite_values"] == 0,
        "standard_forward_final_exact": xnor["standard_forward_final_mode_mismatches"] == 0,
        "standard_forward_logits_exact": xnor["standard_forward_logit_mode_mismatches"] == 0,
        "owner_gradient_active": main["owner_gradient_rms"] > 0,
        "owner_gradient_finite": main["owner_gradient_finite"],
        "roll_restore_exact": main["roll_restore_max_error"] == 0,
        # torch.norm may reduce the same rolled elements in a different floating
        # order; exact restoration above is the bit-level preservation proof.
        "roll_norm_preserved": main["roll_norm_max_error"] <= 1e-6,
        "roll_sign_count_exact": main["roll_sign_count_max_error"] == 0,
        "mask_not_collapsed": 0.20 <= main["native_mask_density"] <= 0.80,
        "ownership_changes_mask": main["native_rolled_mask_difference_fraction"] >= 0.20,
        "hook_input_exact": main["hook_input_max_error"] <= 1e-7,
        "hook_output_exact": main["hook_output_max_error"] <= 1e-7,
        "relation_loss_learns": last_relation < first_relation,
        "real_ownership_margin_positive": last_margin > 0,
        "qk_gradient_nonzero": main["qk_gradient_norm_mean"] > 0,
        "qkv_signs_learn": main["relation_sign_flip_fraction"] > 0,
        "direct_probe_complete": xnor["direct_probe_pairs"] == DIRECT_PROBE_PAIRS,
        "direct_probe_transfer": xnor["direct_probe_native_win_fraction"] >= 0.70,
        "ownership_changes_state": activation["main_control_final_q3_difference_fraction"] >= 0.05,
        "ownership_changes_argmax": activation["main_control_argmax_difference_fraction"] >= 0.05,
        "main_changes_argmax": activation["main_anchor_argmax_difference_fraction"] >= 0.05,
    }
    failures = [name for name, passed in checks.items() if not passed]
    return not failures, failures


def run(self_test):
    originals = {
        "model": G437.JointGLIM,
        "train": G437.train_arm,
        "xnor": G460.q3_bitslice_audit,
        "direct": G460.q3_direct_gate,
        "quality": G437.evaluate_quality,
        "card": G460.CARD,
        "output": G460.OUTPUT,
        "version": G460.CODE_VERSION,
    }
    try:
        G437.JointGLIM = G466.Q3RelationEqualAuxiliaryGLIM
        G437.train_arm = intersection_train_arm
        G460.q3_bitslice_audit = intersection_audit
        G460.q3_direct_gate = intersection_direct_gate
        G437.evaluate_quality = quality_without_probe
        G460.CARD = CARD
        G460.OUTPUT = OUTPUT
        G460.CODE_VERSION = CODE_VERSION
        result = G460.run(self_test)
    finally:
        G437.JointGLIM = originals["model"]
        G437.train_arm = originals["train"]
        G460.q3_bitslice_audit = originals["xnor"]
        G460.q3_direct_gate = originals["direct"]
        G437.evaluate_quality = originals["quality"]
        G460.CARD = originals["card"]
        G460.OUTPUT = originals["output"]
        G460.CODE_VERSION = originals["version"]

    mapping = {
        "GLIM3_460P_SELF_TEST_PASS": "GLIM3_469P_SELF_TEST_PASS",
        "GLIM3_460P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_469P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_460P_QUALITY_FAIL_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_469P_QUALITY_FAIL_CLOSE_FIRST_STATE_CREDIT_INTERSECTION",
        "GLIM3_460P_NO_SCORE_STOP_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_469P_NO_SCORE_STOP_CLOSE_FIRST_STATE_CREDIT_INTERSECTION",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "relation_used_at_inference": False,
            "standard_inference_exact": True,
            "standard_token_weights_equal": True,
            "relation_gradient_added_to_body": False,
            "first_state_credit_sign_intersection": True,
            "ownership_axis": "65_character_training_window",
            "direct_probe_pairs": DIRECT_PROBE_PAIRS,
            "quality_windows": G437.VAL_WINDOWS - DIRECT_PROBE_PAIRS,
            "human_semantic_labels": False,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin first-state surrogate-credit scout with standard inference and "
            "training-window ownership only; not document ownership, true objective gradient, "
            "official 101, packed speed, no-BP, or semantic-understanding promotion"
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
