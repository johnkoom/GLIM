#!/usr/bin/env python3
"""One exact surrogate-BPTT ceiling diagnostic for GRBE content selection."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM4_02_GRAMMAR_ROUTED_BOUNDARY_ELIGIBILITY_LOCAL as grbe
import GLIM4_02_GRBE_CONTENT_SELECTION_LOCAL as selection
import GLIM4_02_PHASE_LOCKED_SPIKE_BRAIN_LOCAL as plsb


ROOT = Path(__file__).resolve().parent
CONTRACT = ROOT / "GLIM4_02_GRBE_EXACT_CREDIT_CEILING_CONTRACT_2026-08-27.md"
SOURCE_RESULT = ROOT / "GLIM4_02_GRBE_CONTENT_SELECTION_RESULT_2026-08-27.json"
SOURCE_CHECKPOINT = ROOT / "GLIM4_02_GRBE_CONTENT_SELECTION_2026-08-27.pt"
EXPECTED_SOURCE_RESULT_SHA256 = "2cf7857db321cba23fe09acb9c16e3f80f72997dc12adf795e08bb5c3755fa98"
EXPECTED_SOURCE_CHECKPOINT_SHA256 = "9bae0d4dbb0eaab8f81b9b361fa8bf214028c3e2aed2e7a6ec461c203934fcfc"
SCHEMA = "GLIM4_02_GRBE_EXACT_CREDIT_CEILING_V1"
LN2 = math.log(2.0)


def surrogate_commit(
    model: grbe.GrammarRoutedBoundaryEligibility,
    events: torch.Tensor,
    state: grbe.MacroState,
) -> grbe.MacroState:
    current = F.linear(events, model.input_synapse)
    current = current + F.linear(state.spike, model.recurrent_synapse) + model.boundary_bias
    membrane = model.membrane_decay * state.membrane + current - state.spike
    distance = membrane - 1.0
    soft = distance / (1.0 + 5.0 * torch.abs(distance))
    hard = (membrane >= 1.0).to(membrane.dtype)
    spike = hard + soft - soft.detach()
    read_trace = model.read_decay * state.read_trace + spike
    pseudo = 1.0 / torch.square(1.0 + 5.0 * torch.abs(distance))
    return grbe.MacroState(membrane, spike, read_trace, pseudo)


def run_bptt_history(
    model: grbe.GrammarRoutedBoundaryEligibility,
    events: torch.Tensor,
) -> grbe.MacroState:
    state = model.initial_state(events.shape[0], events.device)
    for position in range(events.shape[1]):
        state = surrogate_commit(model, events[:, position], state)
    return state


def train_exact(
    label: str,
    model: grbe.GrammarRoutedBoundaryEligibility,
    dataset: grbe.BoundaryDataset,
    event_table: torch.Tensor,
    device: torch.device,
    frozen_body: bool,
) -> dict[str, Any]:
    model.to(device).train()
    parameters = [model.read_synapse, model.delta_bias] if frozen_body else list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=0.002, weight_decay=1.0e-4)
    curve: list[dict[str, float | int]] = []
    steps = bits_seen = backward_calls = 0
    first_gradient_norms: dict[str, float] | None = None
    started = time.perf_counter()
    for epoch in range(80):
        order = np.random.default_rng(selection.SEED + epoch * 101).permutation(
            len(dataset.prior_words)
        )
        epoch_loss_sum = 0.0
        epoch_bits = 0
        for left in range(0, len(order), 64):
            indices = order[left : left + 64]
            batch = grbe.device_batch(dataset, indices, event_table, device)
            optimizer.zero_grad(set_to_none=True)
            state = run_bptt_history(model, batch["events"])
            logits = model.predict(batch["q"], state)
            valid = batch["valid"]
            selected_logits = logits[valid]
            selected_bits = batch["bit"][valid]
            loss_sum = F.binary_cross_entropy_with_logits(
                selected_logits, selected_bits, reduction="sum"
            )
            count = int(valid.sum().item())
            loss = loss_sum / max(count, 1)
            loss.backward()
            backward_calls += 1
            if first_gradient_norms is None:
                first_gradient_norms = {
                    name: 0.0 if parameter.grad is None else float(parameter.grad.norm().item())
                    for name, parameter in model.named_parameters()
                }
            gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            if not bool(torch.isfinite(gradient_norm).item()):
                raise FloatingPointError(f"{label} non-finite gradient")
            optimizer.step()
            epoch_loss_sum += float(loss_sum.detach().item())
            epoch_bits += count
            bits_seen += count
            steps += 1
        if epoch == 0 or epoch + 1 == 80 or (epoch + 1) % 10 == 0:
            row = {
                "epoch": epoch + 1,
                "target_bit_bpc": epoch_loss_sum / max(epoch_bits, 1) / LN2,
            }
            curve.append(row)
            print(
                f"[{label}] epoch={epoch + 1}/80 bit_bpc={row['target_bit_bpc']:.6f}",
                flush=True,
            )
    return {
        "optimizer_steps": steps,
        "target_bits_seen": bits_seen,
        "backward_calls": backward_calls,
        "time_unroll_graph_steps_per_sample": int(dataset.prior_words.shape[1]),
        "first_gradient_norms": first_gradient_norms,
        "curve": curve,
        "seconds": time.perf_counter() - started,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("AUDIT", "RUN"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() or (args.checkpoint is not None and args.checkpoint.exists()):
        raise FileExistsError("refusing to overwrite output or checkpoint")
    if args.mode == "RUN" and args.checkpoint is None:
        raise ValueError("--checkpoint is required in RUN mode")
    started = time.perf_counter()

    if selection.sha256_file(SOURCE_RESULT) != EXPECTED_SOURCE_RESULT_SHA256:
        raise RuntimeError("source result SHA256 mismatch")
    if selection.sha256_file(SOURCE_CHECKPOINT) != EXPECTED_SOURCE_CHECKPOINT_SHA256:
        raise RuntimeError("source checkpoint SHA256 mismatch")
    source_result = json.loads(SOURCE_RESULT.read_text(encoding="utf-8"))
    if source_result.get("verdict") != "GRBE_CONTENT_SELECTION_FAIL__STOP_AND_REAUDIT":
        raise RuntimeError("unexpected source verdict")

    program = plsb.ceps.compile_program()
    event_table_np = grbe.executable_event_table(program)
    true_mapping = np.arange(plsb.LEGAL_WORDS, dtype=np.int32)
    shuffle_mapping, shuffle_audit = plsb.matched_derangement(program, selection.SEED + 1)
    train_bundle = selection.selection_samples(8, False)
    test_bundle = selection.selection_samples(8, True)
    train_true = selection.build_selection_dataset(train_bundle, true_mapping, program)
    test_true = selection.build_selection_dataset(test_bundle, true_mapping, program)
    train_shuffle = selection.build_selection_dataset(train_bundle, shuffle_mapping, program)
    test_shuffle = selection.build_selection_dataset(test_bundle, shuffle_mapping, program)

    sealed = torch.load(SOURCE_CHECKPOINT, map_location="cpu", weights_only=True)
    initial_state = sealed["frozen_state_dict"]
    true_model = grbe.GrammarRoutedBoundaryEligibility(program.base_bias, 48)
    shuffle_model = grbe.GrammarRoutedBoundaryEligibility(program.base_bias, 48)
    frozen_model = grbe.GrammarRoutedBoundaryEligibility(program.base_bias, 48)
    for model in (true_model, shuffle_model, frozen_model):
        model.load_state_dict(initial_state, strict=True)
    identical, identity_error = grbe.state_dict_identity(
        [true_model, shuffle_model, frozen_model]
    )
    exact_gates = {
        "source_result_sha256": selection.sha256_file(SOURCE_RESULT)
        == EXPECTED_SOURCE_RESULT_SHA256,
        "source_checkpoint_sha256": selection.sha256_file(SOURCE_CHECKPOINT)
        == EXPECTED_SOURCE_CHECKPOINT_SHA256,
        "source_verdict_expected": source_result["verdict"]
        == "GRBE_CONTENT_SELECTION_FAIL__STOP_AND_REAUDIT",
        "initial_arms_identical": identical and identity_error == 0.0,
        "same_true_train_words": selection.sha256_array(train_true.prior_words)
        == source_result["provenance"]["true_train_words_sha256"],
        "same_shuffle_train_words": selection.sha256_array(train_shuffle.prior_words)
        == source_result["provenance"]["shuffle_train_words_sha256"],
        "same_train_layouts": selection.sha256_array(train_bundle.metadata.layout_rank)
        == source_result["provenance"]["train_layout_rank_sha256"],
        "same_test_layouts": selection.sha256_array(test_bundle.metadata.layout_rank)
        == source_result["provenance"]["test_layout_rank_sha256"],
        "shuffle_bijection": shuffle_audit["bijection"],
        "model_parameters_10907": sum(p.numel() for p in true_model.parameters()) == 10_907,
    }
    common: dict[str, Any] = {
        "schema": SCHEMA,
        "mode": args.mode,
        "question": (
            "Can the unchanged GRBE state learn marker-selected content when exact "
            "surrogate-BPTT restores recurrent cross-neuron credit?"
        ),
        "configuration": {
            "hidden_size": 48,
            "epochs": 80,
            "batch_size": 64,
            "learning_rate": 0.002,
            "weight_decay": 1.0e-4,
            "gradient_clip": 1.0,
            "training_rule": "exact time-unrolled surrogate-BPTT ceiling",
            "forward_spikes": "hard LIF",
            "backward_spike_derivative": "1/(1+5*abs(membrane-1))^2",
        },
        "exact_gates": exact_gates,
        "step0_identity_max_error": identity_error,
        "model_parameters": sum(p.numel() for p in true_model.parameters()),
        "provenance": {
            "code_sha256": selection.sha256_file(Path(__file__)),
            "contract_sha256": selection.sha256_file(CONTRACT),
            "source_result_sha256": selection.sha256_file(SOURCE_RESULT),
            "source_checkpoint_sha256": selection.sha256_file(SOURCE_CHECKPOINT),
            "grbe_parent_code_sha256": selection.sha256_file(
                ROOT / "GLIM4_02_GRAMMAR_ROUTED_BOUNDARY_ELIGIBILITY_LOCAL.py"
            ),
            "selection_code_sha256": selection.sha256_file(
                ROOT / "GLIM4_02_GRBE_CONTENT_SELECTION_LOCAL.py"
            ),
            "event_table_sha256": selection.sha256_array(event_table_np),
            "true_train_words_sha256": selection.sha256_array(train_true.prior_words),
            "shuffle_train_words_sha256": selection.sha256_array(train_shuffle.prior_words),
        },
    }
    if not all(exact_gates.values()):
        common["verdict"] = "EXACT_CREDIT_CEILING_BLOCKED_BY_INTEGRITY_GATE"
        common["elapsed_seconds"] = time.perf_counter() - started
        selection.save_once(args.output, common)
        print(json.dumps(common, ensure_ascii=False, indent=2))
        return
    if args.mode == "AUDIT":
        common["verdict"] = "EXACT_CREDIT_CEILING_AUDIT_PASS"
        common["elapsed_seconds"] = time.perf_counter() - started
        selection.save_once(args.output, common)
        print(json.dumps(common, ensure_ascii=False, indent=2))
        return

    device = torch.device(args.device)
    event_table = torch.from_numpy(event_table_np).to(device)
    torch.manual_seed(selection.SEED)
    true_training = train_exact("BPTT_TRUE", true_model, train_true, event_table, device, False)
    torch.manual_seed(selection.SEED)
    shuffle_training = train_exact(
        "BPTT_SHUFFLE", shuffle_model, train_shuffle, event_table, device, False
    )
    torch.manual_seed(selection.SEED)
    frozen_training = train_exact(
        "BPTT_FROZEN", frozen_model, train_true, event_table, device, True
    )

    true_model.eval()
    shuffle_model.eval()
    frozen_model.eval()
    test_true_events = event_table[
        torch.from_numpy(test_true.prior_words.astype(np.int64)).to(device)
    ]
    test_shuffle_events = event_table[
        torch.from_numpy(test_shuffle.prior_words.astype(np.int64)).to(device)
    ]
    true_metrics = selection.score_events(true_model, test_true_events, test_true)
    shuffle_metrics = selection.score_events(shuffle_model, test_shuffle_events, test_shuffle)
    frozen_metrics = selection.score_events(frozen_model, test_true_events, test_true)
    reset_metrics = selection.score_events(true_model, test_true_events, test_true, True)
    causal_metrics = {
        operation: selection.score_events(
            true_model,
            selection.alter_events(test_true_events, test_bundle.metadata, operation),
            test_true,
        )
        for operation in (
            "ZERO_MARKERS",
            "SWAP_MARKERS",
            "ZERO_CHO_SOURCE",
            "ZERO_JUNG_SOURCE",
        )
    }

    artifact = {
        "schema": SCHEMA,
        "true_state_dict": {k: v.detach().cpu() for k, v in true_model.state_dict().items()},
        "shuffle_state_dict": {
            k: v.detach().cpu() for k, v in shuffle_model.state_dict().items()
        },
        "frozen_state_dict": {
            k: v.detach().cpu() for k, v in frozen_model.state_dict().items()
        },
        "provenance": common["provenance"],
    }
    torch.save(artifact, args.checkpoint)
    reloaded = torch.load(args.checkpoint, map_location=device, weights_only=True)
    reload_model = grbe.GrammarRoutedBoundaryEligibility(program.base_bias, 48).to(device)
    reload_model.load_state_dict(reloaded["true_state_dict"], strict=True)
    reload_metrics = selection.score_events(reload_model, test_true_events, test_true)
    reload_error = abs(reload_metrics["target_bpc"] - true_metrics["target_bpc"])

    gains = {
        "shuffle_minus_true_bpc": shuffle_metrics["target_bpc"] - true_metrics["target_bpc"],
        "frozen_minus_true_bpc": frozen_metrics["target_bpc"] - true_metrics["target_bpc"],
        "reset_minus_true_bpc": reset_metrics["target_bpc"] - true_metrics["target_bpc"],
        "zero_markers_minus_true_bpc": causal_metrics["ZERO_MARKERS"]["target_bpc"]
        - true_metrics["target_bpc"],
        "swap_markers_minus_true_bpc": causal_metrics["SWAP_MARKERS"]["target_bpc"]
        - true_metrics["target_bpc"],
        "zero_cho_source_minus_true_bpc": causal_metrics["ZERO_CHO_SOURCE"]["target_bpc"]
        - true_metrics["target_bpc"],
        "zero_jung_source_minus_true_bpc": causal_metrics["ZERO_JUNG_SOURCE"]["target_bpc"]
        - true_metrics["target_bpc"],
    }
    selection_gates = {
        "true_beats_shuffle_0_10": gains["shuffle_minus_true_bpc"] >= 0.10,
        "true_beats_frozen_0_10": gains["frozen_minus_true_bpc"] >= 0.10,
        "true_beats_reset_0_10": gains["reset_minus_true_bpc"] >= 0.10,
        "markers_causal_1_00": gains["zero_markers_minus_true_bpc"] >= 1.00,
        "marker_roles_causal_1_00": gains["swap_markers_minus_true_bpc"] >= 1.00,
        "cho_source_causal_1_00": gains["zero_cho_source_minus_true_bpc"] >= 1.00,
        "jung_source_causal_1_00": gains["zero_jung_source_minus_true_bpc"] >= 1.00,
        "true_accuracy_ge_0_75": true_metrics["target_bit_accuracy"] >= 0.75,
        "body_input_gradient_nonzero": (
            true_training["first_gradient_norms"]["input_synapse"] > 0.0
        ),
        "body_recurrent_gradient_nonzero": (
            true_training["first_gradient_norms"]["recurrent_synapse"] > 0.0
        ),
        "backward_executed": all(
            row["backward_calls"] > 0
            for row in (true_training, shuffle_training, frozen_training)
        ),
        "all_finite": all(
            row["finite"]
            for row in (
                true_metrics,
                shuffle_metrics,
                frozen_metrics,
                reset_metrics,
                *causal_metrics.values(),
                reload_metrics,
            )
        ),
        "strict_reload_error_le_1e_9": reload_error <= 1.0e-9,
    }
    passed = all(selection_gates.values())
    common.update(
        {
            "verdict": (
                "EXACT_BPTT_SELECTION_CEILING_PASS__LOCAL_CREDIT_CAUSE_CONFIRMED"
                if passed
                else "EXACT_BPTT_SELECTION_CEILING_FAIL__STATE_OR_IDENTIFIABILITY_CAUSE"
            ),
            "training": {
                "true": true_training,
                "shuffle": shuffle_training,
                "frozen_body": frozen_training,
            },
            "metrics": {
                "true_heldout": true_metrics,
                "shuffle_heldout": shuffle_metrics,
                "frozen_body_heldout": frozen_metrics,
                "reset_heldout": reset_metrics,
                "causal": causal_metrics,
                "strict_reload": reload_metrics,
            },
            "gains": gains,
            "selection_gates": selection_gates,
            "artifact": {
                "path": str(args.checkpoint.resolve()),
                "sha256": selection.sha256_file(args.checkpoint),
                "strict_load": True,
                "reload_target_bpc_abs_error": reload_error,
            },
            "elapsed_seconds": time.perf_counter() - started,
            "claim_boundary": (
                "exact surrogate-BPTT expressivity/credit ceiling on the sealed synthetic "
                "selection task; not a promoted algorithm, natural-language result, novelty, "
                "or efficiency claim"
            ),
        }
    )
    selection.save_once(args.output, common)
    print(json.dumps(common, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
