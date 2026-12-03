#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 495P: lossless one-source Q3/XNOR native relation pointer."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parent


def import_file(path: Path, name: str) -> Any:
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


G494 = import_file(ROOT / "GLIM3_494P_Q3_XNOR_SELF_SUPERVISED_NATIVE_RELATION_GATE.py", "glim3_495_g494")
G493 = G494.G493
CARD = ROOT / "GLIM3_495P_Q3_XNOR_무손실이산관계포인터_CARD.md"
OUTPUT = ROOT / "_glim3_495p_local" / "glim3_495p_results.json"
CODE_VERSION = "GLIM3_495P_LOSSLESS_DISCRETE_RELATION_POINTER_V1"


class HardOneHotSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, soft: torch.Tensor) -> torch.Tensor:
        index = soft.argmax(dim=-1, keepdim=True)
        return torch.zeros_like(soft).scatter_(-1, index, 1.0)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        return (gradient,)


class LosslessPointerMemory(G494.NativeRelationMemory494):
    def forward(self, token_ids: torch.Tensor, mode: str = "main", return_internal: bool = False) -> Any:
        if mode not in {"main", "value_roll", "hidden_value"}:
            raise ValueError(mode)
        identity = self.base.encode_ids(token_ids)
        first = self.base.context_layers[0](identity, context_mode="full")
        soft, diagnostics = self._attention(first)
        hard = HardOneHotSTE.apply(soft)
        hard[:, 0] = 0.0
        source_ids = torch.zeros_like(token_ids)
        if mode == "value_roll":
            value_owner = torch.roll(identity, shifts=1, dims=0)
            id_owner = torch.roll(token_ids, shifts=1, dims=0)
        else:
            value_owner = identity
            id_owner = token_ids
        source_ids[:, :-1] = id_owner[:, 1:]
        values = first if mode == "hidden_value" else self._successors(value_owner)
        message = self.core.fixed_word(torch.matmul(hard, values.float()))
        relation_state = self.relation_layer(message, context_mode="full")
        correction = self.fusion(torch.cat((first, relation_state), dim=-1))
        fused = self.core.fixed_word(first + 0.5 * correction)
        final = self.base.context_layers[1](fused, context_mode="full")
        logits = self.base.score_states(final)
        if return_internal:
            diagnostics = {
                **diagnostics,
                "attention": soft,
                "hard_attention": hard,
                "source_ids": source_ids,
                "values": values,
                "message": message,
                "relation_state": relation_state,
            }
            return logits, first, fused, final, diagnostics
        return logits


def make_native(core: Any, frame_table: torch.Tensor, state: dict[str, torch.Tensor], device: torch.device) -> LosslessPointerMemory:
    torch.manual_seed(G493.INIT_SEED)
    torch.cuda.manual_seed_all(G493.INIT_SEED)
    model = LosslessPointerMemory(core, frame_table).to(device)
    model.load_state_dict(state, strict=True)
    return model


@torch.no_grad()
def pointer_audit(model: LosslessPointerMemory, data: dict[str, Any], device: torch.device) -> dict[str, Any]:
    model.eval()
    row_error = 0.0
    future_nonzero = mismatch = total = 0
    for offset in range(0, G493.DIRECT_WINDOWS, G493.BATCH_SIZE):
        x, _ = G493.pack(
            data["val_ids"], data["direct_starts"][offset:offset + G493.BATCH_SIZE], device
        )
        _, _, _, _, diag = model(x, "main", True)
        hard = diag["hard_attention"]
        row_error = max(row_error, float((hard[:, 1:].sum(-1) - 1).abs().max()))
        length = hard.size(-1)
        forbidden = torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=0)
        future_nonzero += int(torch.count_nonzero(hard.masked_select(forbidden.view(1, length, length))))
        index = hard[:, 1:].argmax(-1)
        values = diag["values"]
        chosen = values.gather(1, index.unsqueeze(-1).expand(-1, -1, values.size(-1)))
        actual = diag["message"][:, 1:]
        mismatch += int(torch.count_nonzero(actual != chosen))
        total += int(actual.numel())
    return {
        "active_row_sum_max_error": row_error,
        "future_pointer_nonzero": future_nonzero,
        "selected_value_q3_mismatches": mismatch,
        "selected_value_q3_tested": total,
        "selected_value_exact_fraction": 1.0 - mismatch / max(total, 1),
    }


def direct_gate(
    xnor: dict[str, Any],
    activation: dict[str, Any],
    training: dict[str, Any],
    target_mass: dict[str, float],
    pointer: dict[str, Any],
) -> tuple[bool, list[str], dict[str, bool]]:
    checks = {
        "packed_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "causal_exact": activation["future_attention_mass"] == 0.0 and pointer["future_pointer_nonzero"] == 0,
        "soft_row_sum_exact": activation["attention_row_sum_max_error"] <= 1e-6,
        "hard_row_sum_exact": pointer["active_row_sum_max_error"] == 0.0,
        "selected_value_exact": pointer["selected_value_q3_mismatches"] == 0,
        "message_owner_difference_ge_20pct": activation["same_model_message_owner_difference"] >= 0.20,
        "relation_state_owner_difference_ge_20pct": activation["same_model_relation_state_owner_difference"] >= 0.20,
        "final_state_owner_difference_ge_20pct": activation["same_model_final_state_owner_difference"] >= 0.20,
        "trained_owner_argmax_difference_ge_5pct": activation["trained_arm_argmax_owner_difference"] >= 0.05,
        "trained_hidden_argmax_difference_ge_5pct": activation["trained_arm_argmax_hidden_difference"] >= 0.05,
        "relation_eligible_ge_20pct": target_mass["eligible_fraction"] >= 0.20,
        "main_target_mass_gap_ge_002": target_mass["target_attention_mass_gap"] >= 0.02,
        "main_and_roll_signs_changed": all(
            training[a]["parity_sign_flip_fraction"] > 0 for a in ("main", "value_roll")
        ),
        "all_relation_objective_gradients_nonzero": all(
            training[a]["relation_objective_gradient_batches"] > 0
            for a in ("main", "value_roll", "hidden_value")
        ),
        "all_parameters_finite": all(v["nonfinite_parameters"] == 0 for v in training.values()),
    }
    failures = [name for name, passed in checks.items() if not passed]
    return not failures, failures, checks


def run(self_test_only: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise G493.GateError("495P requires CUDA")
    device = torch.device("cuda")
    core = G493.import_file(G493.CORE_PATH, "glim3_495_core")
    xnor_module = G493.import_file(G493.XNOR_PATH, "glim3_495_xnor")
    core.DEVICE = device
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    payload = torch.load(G493.CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    char2idx = payload["char2idx"]
    idx2char = {index: char for char, index in char2idx.items()}
    frame_table = core.build_frame_table(idx2char)
    data = G493.load_data(char2idx)
    if data["audit"]["train_oov"] or data["audit"]["validation_oov"]:
        raise G493.GateError("OOV in registered data")
    torch.manual_seed(G493.INIT_SEED)
    torch.cuda.manual_seed_all(G493.INIT_SEED)
    template = LosslessPointerMemory(core, frame_table)
    native_state = copy.deepcopy(template.state_dict())
    clean_state = copy.deepcopy(template.base.state_dict())
    native_digest = G493.tensor_digest(native_state)
    clean_digest = G493.tensor_digest(clean_state)
    del template
    preflight = G493.structural_self_test(core, native_state, frame_table, data, device)
    if self_test_only:
        scratch = make_native(core, frame_table, native_state, device)
        pointer = pointer_audit(scratch, data, device)
        result = {
            "verdict": "GLIM3_495P_ACTUAL_TYPE_SELF_TEST_PASS",
            "preflight": preflight,
            "pointer": pointer,
            "elapsed_seconds": time.perf_counter() - started,
        }
        G493.atomic_json(OUTPUT.with_name("glim3_495p_self_test.json"), result)
        return result
    models: dict[str, nn.Module] = {
        arm: make_native(core, frame_table, native_state, device)
        for arm in ("main", "value_roll", "hidden_value")
    }
    models["clean"] = G493.make_clean(core, frame_table, clean_state, device)
    if not all(G493.tensor_digest(models[a].state_dict()) == native_digest for a in ("main", "value_roll", "hidden_value")):
        raise G493.GateError("native initialization mismatch")
    if G493.tensor_digest(models["clean"].state_dict()) != clean_digest:
        raise G493.GateError("clean initialization mismatch")
    training = {
        arm: G494.train_arm(arm, models[arm], data, device, started)
        for arm in ("main", "value_roll", "hidden_value", "clean")
    }
    xnor = G493.xnor_audit(models["main"], data, device, xnor_module)
    activation = G493.activation_audit(models, data, device, started)
    target_mass = G494.target_mass_audit(models, data, device)
    pointer = pointer_audit(models["main"], data, device)
    direct_pass, direct_failures, direct_checks = direct_gate(
        xnor, activation, training, target_mass, pointer
    )
    quality = G493.evaluate_quality(models, data, device, started) if direct_pass else None
    if not direct_pass:
        verdict = "GLIM3_495P_NO_SCORE_STOP_LOSSLESS_POINTER"
    elif quality is not None and quality["quality_gate_pass"]:
        verdict = "GLIM3_495P_QUALITY_PASS_NEEDS_512_PROMOTION"
    else:
        verdict = "GLIM3_495P_QUALITY_FAIL_CLOSE_LOSSLESS_POINTER"
    elapsed = time.perf_counter() - started
    result = {
        "verdict": verdict,
        "code_version": CODE_VERSION,
        "device": torch.cuda.get_device_name(0),
        "elapsed_seconds": elapsed,
        "configuration": {
            "dim": G493.DIM,
            "sequence_length": G493.SEQ_LEN,
            "train_windows": G493.TRAIN_WINDOWS,
            "direct_windows": G493.DIRECT_WINDOWS,
            "quality_windows": G493.QUALITY_WINDOWS,
            "epochs": G493.EPOCHS,
            "batch_size": G493.BATCH_SIZE,
            "hard_single_pointer_forward": True,
            "soft_attention_backward_only": True,
            "output_helper_at_inference": False,
        },
        "data": data["audit"],
        "preflight": preflight,
        "training": training,
        "xnor": xnor,
        "activation": activation,
        "target_mass": target_mass,
        "pointer": pointer,
        "direct_checks": direct_checks,
        "direct_gate_pass": direct_pass,
        "direct_gate_failures": direct_failures,
        "quality": quality,
        "cost": {
            "unique_natural_characters": (G493.TRAIN_WINDOWS + G493.VAL_WINDOWS) * (G493.SEQ_LEN + 1),
            "total_training_next_tokens": sum(v["seen_next_tokens"] for v in training.values()),
            "tool_process_runs": 1,
            "agents": 1,
        },
        "budget_le_600_seconds": elapsed <= G493.DEADLINE_SECONDS,
        "asset_hashes": {
            "checkpoint": G493.sha256_file(G493.CHECKPOINT),
            "core": G493.sha256_file(G493.CORE_PATH),
            "parent_494": G493.sha256_file(ROOT / "GLIM3_494P_Q3_XNOR_SELF_SUPERVISED_NATIVE_RELATION_GATE.py"),
            "code": G493.sha256_file(Path(__file__)),
            "card": G493.sha256_file(CARD),
        },
        "claim_boundary": "dim64 exact one-source native relation pointer screen; no 100M, generation, no-BP, or fully-packed promotion claim",
    }
    G493.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    print(run(args.self_test)["verdict"])


if __name__ == "__main__":
    main()
