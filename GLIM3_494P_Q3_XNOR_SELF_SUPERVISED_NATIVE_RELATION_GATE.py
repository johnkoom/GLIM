#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 494P: next-character self-supervision for native Q3 relation memory."""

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


ROOT = Path(__file__).resolve().parent


def import_file(path: Path, name: str) -> Any:
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


G493 = import_file(ROOT / "GLIM3_493P_Q3_XNOR_NATIVE_RELATION_MEMORY_GATE.py", "glim3_494_g493")
CARD = ROOT / "GLIM3_494P_Q3_XNOR_자기지도관계몸통_CARD.md"
OUTPUT = ROOT / "_glim3_494p_local" / "glim3_494p_results.json"
CODE_VERSION = "GLIM3_494P_SELF_SUPERVISED_NATIVE_RELATION_V1"
RELATION_MIX = 1.0 / 8.0
PARITY_LR = 0.02


class NativeRelationMemory494(G493.NativeRelationMemory):
    def forward(self, token_ids: torch.Tensor, mode: str = "main", return_internal: bool = False) -> Any:
        if mode not in {"main", "value_roll", "hidden_value"}:
            raise ValueError(mode)
        identity = self.base.encode_ids(token_ids)
        first = self.base.context_layers[0](identity, context_mode="full")
        attention, diagnostics = self._attention(first)
        source_ids = torch.zeros_like(token_ids)
        if mode == "value_roll":
            value_owner = torch.roll(identity, shifts=1, dims=0)
            id_owner = torch.roll(token_ids, shifts=1, dims=0)
        else:
            value_owner = identity
            id_owner = token_ids
        source_ids[:, :-1] = id_owner[:, 1:]
        if mode == "hidden_value":
            values = first
        else:
            values = self._successors(value_owner)
        message = self.core.fixed_word(torch.matmul(attention, values.float()))
        relation_state = self.relation_layer(message, context_mode="full")
        correction = self.fusion(torch.cat((first, relation_state), dim=-1))
        fused = self.core.fixed_word(first + 0.5 * correction)
        final = self.base.context_layers[1](fused, context_mode="full")
        logits = self.base.score_states(final)
        if return_internal:
            diagnostics = {
                **diagnostics,
                "attention": attention,
                "source_ids": source_ids,
                "message": message,
                "relation_state": relation_state,
            }
            return logits, first, fused, final, diagnostics
        return logits


def make_native(core: Any, frame_table: torch.Tensor, state: dict[str, torch.Tensor], device: torch.device) -> NativeRelationMemory494:
    torch.manual_seed(G493.INIT_SEED)
    torch.cuda.manual_seed_all(G493.INIT_SEED)
    model = NativeRelationMemory494(core, frame_table).to(device)
    model.load_state_dict(state, strict=True)
    return model


def train_arm(
    arm: str,
    model: nn.Module,
    data: dict[str, Any],
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    mode = {"main": "main", "value_roll": "value_roll", "hidden_value": "hidden_value"}.get(arm)
    if mode is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=G493.LR, weight_decay=G493.WEIGHT_DECAY)
    else:
        parity = [model.parity_shadow]  # type: ignore[attr-defined]
        rest = [p for p in model.parameters() if p is not parity[0]]
        optimizer = torch.optim.AdamW([
            {"params": rest, "lr": G493.LR, "weight_decay": G493.WEIGHT_DECAY},
            {"params": parity, "lr": PARITY_LR, "weight_decay": 0.0},
        ])
    initial_vector = torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters()])
    initial_sign = (model.parity_shadow.detach() >= 0).cpu() if mode is not None else None  # type: ignore[attr-defined]
    rng = np.random.default_rng(G493.ORDER_SEED)
    steps = seen = nonzero_batches = relation_nonzero_batches = relation_objective_grad_batches = 0
    eligible = active = 0
    history: list[dict[str, float]] = []
    model.train()
    for epoch in range(G493.EPOCHS):
        order = rng.permutation(G493.TRAIN_WINDOWS)
        base_losses: list[float] = []
        relation_losses: list[float] = []
        for offset in range(0, G493.TRAIN_WINDOWS, G493.BATCH_SIZE):
            if time.perf_counter() - started > G493.DEADLINE_SECONDS:
                raise G493.GateError(f"deadline exceeded while training {arm}")
            chosen = order[offset:offset + G493.BATCH_SIZE]
            x, y = G493.pack(data["train_ids"], data["train_starts"][chosen], device)
            optimizer.zero_grad(set_to_none=True)
            if mode is None:
                logits = model(x)
                relation_loss = None
                loss = G493.training_loss(logits, y)
            else:
                logits, _, _, _, diag = model(x, mode, True)
                base_loss = G493.training_loss(logits, y)
                target_match = (y[:, :, None] == diag["source_ids"][:, None, :])
                target_mass = (diag["attention"] * target_match).sum(-1)
                base_probability = torch.softmax(logits.float(), dim=-1).gather(
                    -1, y.unsqueeze(-1)
                ).squeeze(-1).detach()
                relation_probability = (1.0 - RELATION_MIX) * base_probability + RELATION_MIX * target_mass
                relation_loss = -torch.log(
                    relation_probability.clamp_min(torch.finfo(torch.float32).tiny)
                ).mean()
                loss = base_loss + relation_loss
                eligible += int(target_match.any(-1).sum())
                active += int(y.numel())
                relation_gradient = torch.autograd.grad(
                    relation_loss,
                    model.parity_shadow,
                    retain_graph=True,
                    allow_unused=True,
                )[0]
                if relation_gradient is not None and bool(torch.count_nonzero(relation_gradient)):
                    relation_objective_grad_batches += 1
                base_losses.append(float(base_loss.detach()))
                relation_losses.append(float(relation_loss.detach()))
            if not bool(torch.isfinite(loss)):
                raise G493.GateError(f"nonfinite loss in {arm}")
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            if any(bool(torch.count_nonzero(g)) for g in grads):
                nonzero_batches += 1
            if mode is not None:
                relation_parameters = [model.parity_shadow, *model.relation_layer.parameters(), *model.fusion.parameters()]
                if any(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in relation_parameters):
                    relation_nonzero_batches += 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            G493.clamp_latents(model)
            if mode is None:
                base_losses.append(float(loss.detach()))
            steps += 1
            seen += int(y.numel())
        history.append({
            "epoch": epoch + 1,
            "mean_base_loss": float(np.mean(base_losses)),
            "mean_relation_loss": float(np.mean(relation_losses)) if relation_losses else None,
        })
    final_vector = torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters()])
    sign_flip = (
        float(((model.parity_shadow.detach() >= 0).cpu() != initial_sign).float().mean())
        if mode is not None else None
    )
    return {
        "steps": steps,
        "seen_next_tokens": seen,
        "parameter_changed_fraction": float((final_vector != initial_vector).float().mean()),
        "parity_sign_flip_fraction": sign_flip,
        "nonzero_gradient_batches": nonzero_batches,
        "relation_nonzero_gradient_batches": relation_nonzero_batches if mode is not None else None,
        "relation_objective_gradient_batches": relation_objective_grad_batches if mode is not None else None,
        "relation_eligible_fraction": eligible / active if active else None,
        "nonfinite_parameters": int(sum(torch.count_nonzero(~p.detach().isfinite()).item() for p in model.parameters())),
        "history": history,
    }


@torch.no_grad()
def target_mass_audit(models: dict[str, nn.Module], data: dict[str, Any], device: torch.device) -> dict[str, float]:
    mass = {"main": 0.0, "value_roll": 0.0}
    eligible = active = 0
    for offset in range(0, G493.DIRECT_WINDOWS, G493.BATCH_SIZE):
        x, y = G493.pack(
            data["val_ids"], data["direct_starts"][offset:offset + G493.BATCH_SIZE], device
        )
        for arm in mass:
            _, _, _, _, diag = models[arm](x, arm, True)
            matches = y[:, :, None] == diag["source_ids"][:, None, :]
            mass[arm] += float((diag["attention"] * matches).sum())
            if arm == "main":
                eligible += int(matches.any(-1).sum())
                active += int(y.numel())
    denominator = G493.DIRECT_WINDOWS * G493.SEQ_LEN
    return {
        "main_target_attention_mass": mass["main"] / denominator,
        "value_roll_target_attention_mass": mass["value_roll"] / denominator,
        "target_attention_mass_gap": (mass["main"] - mass["value_roll"]) / denominator,
        "eligible_fraction": eligible / active,
    }


def run(self_test_only: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise G493.GateError("494P requires CUDA")
    if G493.sha256_file(G493.CHECKPOINT) != G493.EXPECTED_CHECKPOINT:
        raise G493.GateError("checkpoint hash mismatch")
    device = torch.device("cuda")
    core = G493.import_file(G493.CORE_PATH, "glim3_494_core")
    xnor_module = G493.import_file(G493.XNOR_PATH, "glim3_494_xnor")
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
    template = NativeRelationMemory494(core, frame_table)
    native_state = copy.deepcopy(template.state_dict())
    clean_state = copy.deepcopy(template.base.state_dict())
    native_digest = G493.tensor_digest(native_state)
    clean_digest = G493.tensor_digest(clean_state)
    del template
    preflight = G493.structural_self_test(core, native_state, frame_table, data, device)
    if self_test_only:
        result = {
            "verdict": "GLIM3_494P_ACTUAL_TYPE_SELF_TEST_PASS",
            "code_version": CODE_VERSION,
            "preflight": preflight,
            "elapsed_seconds": time.perf_counter() - started,
        }
        G493.atomic_json(OUTPUT.with_name("glim3_494p_self_test.json"), result)
        return result

    models: dict[str, nn.Module] = {
        arm: make_native(core, frame_table, native_state, device)
        for arm in ("main", "value_roll", "hidden_value")
    }
    models["clean"] = G493.make_clean(core, frame_table, clean_state, device)
    initial_native_equal = all(G493.tensor_digest(models[a].state_dict()) == native_digest for a in ("main", "value_roll", "hidden_value"))
    initial_clean_equal = G493.tensor_digest(models["clean"].state_dict()) == clean_digest
    common_base_equal = all(
        G493.tensor_digest(models[a].base.state_dict()) == clean_digest
        for a in ("main", "value_roll", "hidden_value")
    )
    if not (initial_native_equal and initial_clean_equal and common_base_equal):
        raise G493.GateError("initial state mismatch")

    training = {
        arm: train_arm(arm, models[arm], data, device, started)
        for arm in ("main", "value_roll", "hidden_value", "clean")
    }
    xnor = G493.xnor_audit(models["main"], data, device, xnor_module)
    activation = G493.activation_audit(models, data, device, started)
    target_mass = target_mass_audit(models, data, device)
    base_pass, base_failures = G493.direct_gate(xnor, activation, training)
    extra_checks = {
        "relation_eligible_ge_20pct": target_mass["eligible_fraction"] >= 0.20,
        "main_target_mass_gap_ge_002": target_mass["target_attention_mass_gap"] >= 0.02,
        "relation_objective_gradients_nonzero": all(
            training[a]["relation_objective_gradient_batches"] > 0
            for a in ("main", "value_roll", "hidden_value")
        ),
    }
    direct_failures = base_failures + [name for name, passed in extra_checks.items() if not passed]
    direct_pass = base_pass and all(extra_checks.values())
    quality = G493.evaluate_quality(models, data, device, started) if direct_pass else None
    if not direct_pass:
        verdict = "GLIM3_494P_NO_SCORE_STOP_SELF_SUPERVISED_NATIVE_RELATION"
    elif quality is not None and quality["quality_gate_pass"]:
        verdict = "GLIM3_494P_QUALITY_PASS_NEEDS_512_PROMOTION"
    else:
        verdict = "GLIM3_494P_QUALITY_FAIL_CLOSE_SELF_SUPERVISED_NATIVE_RELATION"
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
            "body_lr": G493.LR,
            "parity_lr": PARITY_LR,
            "relation_mix": RELATION_MIX,
            "output_helper_at_inference": False,
            "human_semantic_labels": False,
            "external_models_weights_embeddings": False,
        },
        "data": data["audit"],
        "preflight": preflight,
        "initialization": {
            "native_relation_arms_equal": initial_native_equal,
            "clean_equal": initial_clean_equal,
            "common_base_equal_all_arms": common_base_equal,
        },
        "training": training,
        "xnor": xnor,
        "activation": activation,
        "target_mass": target_mass,
        "direct_gate_pass": direct_pass,
        "direct_gate_failures": direct_failures,
        "quality": quality,
        "cost": {
            "unique_natural_characters": (G493.TRAIN_WINDOWS + G493.VAL_WINDOWS) * (G493.SEQ_LEN + 1),
            "total_training_next_tokens": sum(v["seen_next_tokens"] for v in training.values()),
            "under_one_percent_of_50m_unique": True,
            "tool_process_runs": 1,
            "agents": 1,
        },
        "budget_le_600_seconds": elapsed <= G493.DEADLINE_SECONDS,
        "asset_hashes": {
            "checkpoint": G493.sha256_file(G493.CHECKPOINT),
            "core": G493.sha256_file(G493.CORE_PATH),
            "parent_493": G493.sha256_file(ROOT / "GLIM3_493P_Q3_XNOR_NATIVE_RELATION_MEMORY_GATE.py"),
            "code": G493.sha256_file(Path(__file__)),
            "card": G493.sha256_file(CARD),
        },
        "claim_boundary": "dim64 self-supervised native relation screen; no 100M, generation, no-BP, or fully-packed promotion claim",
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
