#!/usr/bin/env python3
"""GLIM3_23: direct XNOR relation versus one shared projected relation."""

import gc
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

import GLIM3_21_COLAB as g21
import GLIM3_22_COLAB as g22


CODE_VERSION = "GLIM3_23"
SOURCE_CHECKPOINT_PATH = os.environ.get(
    "GLIM3_23_SOURCE_CHECKPOINT",
    "/content/drive/MyDrive/glim3_22_direct_relation.pt",
)
RESULTS_PATH = os.environ.get(
    "GLIM3_23_RESULTS",
    "/content/drive/MyDrive/glim3_23_projected_relation_results.json",
)
CHECKPOINT_PATH = os.environ.get(
    "GLIM3_23_CHECKPOINT",
    "/content/drive/MyDrive/glim3_23_relation_winner.pt",
)

TRAIN_STEPS = 250
EVAL_WINDOWS = 256
PROJECTED_MIX = 1.0 / 2.0
SEMANTIC_GAIN_GATE = 0.002
BPC_COST_GATE = 0.015
PARAMETER_RATIO_GATE = 1.015
REPEAT4_GATE = 0.10
CYCLE_GATE = 0.20
CROSS6_GATE = 0.10
UNIQUE_GATE = 0.30
SEED = g21.SEED


class SharedProjectedRelationLayer(g22.DirectXNORRelationLayer):
    """Re-key the raw XNOR relation through one projection shared by all layers."""

    def __init__(self, dim, shared_projection):
        super().__init__(dim)
        # The projection is registered once on the model, not six times here.
        object.__setattr__(self, "_shared_relation_projection", shared_projection)

    def _apply_context(self, current, memory):
        updated, read_gate = g21.GLIMBitMeasureLayer._apply_context(
            self, current, memory
        )
        direct_relation = self._horizon_bind(current, memory)
        projected_relation = self._shared_relation_projection(direct_relation)
        relation = g21.fixed_word(
            direct_relation + PROJECTED_MIX * projected_relation
        )
        binary_read = (g21.hard_sign(read_gate - 0.5) + 1.0) * 0.5
        updated = g21.fixed_word(
            updated + g22.RELATION_SCALE * binary_read * relation
        )
        return updated, read_gate


def _atomic_json_dump(payload, path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def _load_source_payload(data):
    if not os.path.exists(SOURCE_CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"GLIM3_22 checkpoint not found: {SOURCE_CHECKPOINT_PATH}"
        )
    payload = g21._torch_load_checkpoint(SOURCE_CHECKPOINT_PATH)
    required = {
        "model_state",
        "probe_state",
        "core_optimizer_state",
        "probe_optimizer_state",
        "char2idx",
        "result",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise KeyError(f"source checkpoint missing keys: {missing}")
    result = payload["result"]
    if result.get("code_version") != "GLIM3_22":
        raise AssertionError("23 must start from the exact GLIM3_22 checkpoint")
    if result.get("verdict") != "DIRECT_XNOR_RELATION_PASS":
        raise AssertionError("23 requires the registered GLIM3_22 direct-XNOR pass")
    if payload["char2idx"] != data.char2idx:
        raise AssertionError("checkpoint and corpus vocabularies differ")
    return payload


def _replace_with_direct_layers(model):
    layers = []
    for base_layer in model.context_layers:
        layer = g22.DirectXNORRelationLayer(model.dim).to(g21.DEVICE)
        layer.load_state_dict(base_layer.state_dict(), strict=True)
        layers.append(layer)
    model.context_layers = nn.ModuleList(layers)


def _replace_with_projected_layers(model):
    shared_projection = g21.BitSliceLinear(
        model.dim, model.dim, bias=False
    ).to(g21.DEVICE)
    model.add_module("shared_relation_projection", shared_projection)
    layers = []
    for base_layer in model.context_layers:
        layer = SharedProjectedRelationLayer(
            model.dim, shared_projection
        ).to(g21.DEVICE)
        layer.load_state_dict(base_layer.state_dict(), strict=True)
        layers.append(layer)
    model.context_layers = nn.ModuleList(layers)


def _build_arm(data, payload, architecture):
    torch.manual_seed(SEED + 23001)
    model = g21.GLIMBitWordLM(data.frame_table.to(g21.DEVICE)).to(g21.DEVICE)
    probe = g21.DetachedSemanticProbe(
        g21.BINARY_DIM, len(data.char2idx)
    ).to(g21.DEVICE)
    model.load_state_dict(payload["model_state"], strict=True)
    probe.load_state_dict(payload["probe_state"], strict=True)
    if architecture == "direct_xnor":
        _replace_with_direct_layers(model)
    elif architecture == "shared_projected":
        _replace_with_projected_layers(model)
    else:
        raise ValueError(f"unknown architecture: {architecture}")
    return model, probe


def _make_optimizers(model, probe, payload, architecture):
    if architecture == "shared_projected":
        common_parameters = [
            parameter
            for name, parameter in model.named_parameters()
            if not name.startswith("shared_relation_projection.")
        ]
        core_optimizer = torch.optim.AdamW(
            common_parameters, lr=g21.CONTINUE_START_LR, weight_decay=0.01
        )
        core_optimizer.load_state_dict(payload["core_optimizer_state"])
        core_optimizer.add_param_group(
            {
                "params": list(model.shared_relation_projection.parameters()),
                "lr": g21.CONTINUE_START_LR,
                "weight_decay": 0.01,
            }
        )
    else:
        core_optimizer = torch.optim.AdamW(
            model.parameters(), lr=g21.CONTINUE_START_LR, weight_decay=0.01
        )
        core_optimizer.load_state_dict(payload["core_optimizer_state"])
    probe_optimizer = torch.optim.AdamW(
        probe.parameters(), lr=g21.CONTINUE_START_LR, weight_decay=0.01
    )
    probe_optimizer.load_state_dict(payload["probe_optimizer_state"])
    scaler = (
        torch.amp.GradScaler("cuda", enabled=g21.USE_SCALER)
        if g21.USE_SCALER
        else None
    )
    return core_optimizer, probe_optimizer, scaler


def _sample_training_starts(data):
    rng = np.random.default_rng(SEED + 23002)
    count = TRAIN_STEPS * g21.BATCH_SIZE
    indices = rng.choice(
        len(data.train_starts), size=count, replace=False, shuffle=True
    )
    return data.train_starts[indices]


def _train_arm(name, data, payload, sampled_starts, architecture):
    model, probe = _build_arm(data, payload, architecture)
    core_optimizer, probe_optimizer, scaler = _make_optimizers(
        model, probe, payload, architecture
    )
    projection_sign_before = None
    if architecture == "shared_projected":
        projection_sign_before = (
            model.shared_relation_projection.weight.detach() >= 0
        ).clone()
    initial_eval = g21.evaluate(
        model,
        probe,
        data.val_starts,
        data.val_ids,
        EVAL_WINDOWS,
        SEED + 23003,
    )
    initial_prefix = g22.prefix_dependency(model, data)
    model.train()
    probe.train()
    history = []
    started = time.perf_counter()
    for step, offset in enumerate(
        range(0, len(sampled_starts), g21.BATCH_SIZE), start=1
    ):
        if step > TRAIN_STEPS:
            break
        starts = sampled_starts[offset : offset + g21.BATCH_SIZE]
        x, y = g21.pack_batch(starts, data.text_ids)
        core_lr = g21._set_continue_lr21(core_optimizer, step)
        probe_lr = g21._set_continue_lr21(probe_optimizer, step)
        core_optimizer.zero_grad(set_to_none=True)
        probe_optimizer.zero_grad(set_to_none=True)
        with g21.autocast_ctx():
            logits, states = model(x, return_states=True)
            core_loss = g21.training_cross_entropy(logits, y)
            probe_states = states[:, g21.PROBE_STRIDE - 1 :: g21.PROBE_STRIDE]
            probe_targets = y[:, g21.PROBE_STRIDE - 1 :: g21.PROBE_STRIDE]
            probe_logits = probe(probe_states)
            probe_loss = g21.training_cross_entropy(probe_logits, probe_targets)
            total_loss = core_loss + probe_loss
        if not torch.isfinite(total_loss).item():
            raise FloatingPointError(f"{name}: non-finite loss at step {step}")
        if g21.USE_SCALER:
            scaler.scale(total_loss).backward()
            scaler.unscale_(core_optimizer)
            scaler.unscale_(probe_optimizer)
            core_grad = torch.nn.utils.clip_grad_norm_(
                model.parameters(), g21.MAX_GRAD_NORM
            )
            probe_grad = torch.nn.utils.clip_grad_norm_(
                probe.parameters(), g21.MAX_GRAD_NORM
            )
            scaler.step(core_optimizer)
            scaler.step(probe_optimizer)
            scaler.update()
        else:
            total_loss.backward()
            core_grad = torch.nn.utils.clip_grad_norm_(
                model.parameters(), g21.MAX_GRAD_NORM
            )
            probe_grad = torch.nn.utils.clip_grad_norm_(
                probe.parameters(), g21.MAX_GRAD_NORM
            )
            core_optimizer.step()
            probe_optimizer.step()
        if not torch.isfinite(core_grad).item() or not torch.isfinite(probe_grad).item():
            raise FloatingPointError(f"{name}: non-finite gradient at step {step}")
        g21.clamp_binary_latents(model)
        record = {
            "step": step,
            "core_loss": float(core_loss.item()),
            "probe_loss": float(probe_loss.item()),
            "core_grad": float(core_grad),
            "probe_grad": float(probe_grad),
            "core_lr": float(core_lr),
            "probe_lr": float(probe_lr),
        }
        history.append(record)
        if step == 1 or step % 50 == 0:
            print(
                f"[23-TRAIN/{name}] {step}/{TRAIN_STEPS} "
                f"core={record['core_loss']:.4f} probe={record['probe_loss']:.4f} "
                f"grad={record['core_grad']:.3f} lr={record['core_lr']:.2e}"
            )
    elapsed = time.perf_counter() - started
    model.eval()
    probe.eval()
    final_eval = g21.evaluate(
        model,
        probe,
        data.val_starts,
        data.val_ids,
        EVAL_WINDOWS,
        SEED + 23003,
    )
    final_prefix = g22.prefix_dependency(model, data)
    runs, generation = g21.packed_generation_set21(model, data, f"23-{name}")
    projection_flip = 0.0
    if architecture == "shared_projected":
        projection_sign_after = model.shared_relation_projection.weight.detach() >= 0
        projection_flip = float(
            (projection_sign_after != projection_sign_before).float().mean().item()
        )
    return {
        "name": name,
        "architecture": architecture,
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "initial_validation": initial_eval,
        "final_validation": final_eval,
        "initial_prefix_dependency": initial_prefix,
        "final_prefix_dependency": final_prefix,
        "generation": generation,
        "runs": runs,
        "projection_sign_flip": projection_flip,
        "history": history,
        "elapsed_seconds": float(elapsed),
    }, model, probe, core_optimizer, probe_optimizer, scaler


def _release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def run(data):
    payload = _load_source_payload(data)
    source_candidate = payload["result"]["candidate"]
    print(
        f"[SOURCE-23] {SOURCE_CHECKPOINT_PATH} "
        f"BPC={source_candidate['final_validation']['glim_bpc']:.4f} "
        "strict-load=PASS vocab=PASS"
    )
    sampled_starts = _sample_training_starts(data)

    direct, direct_model, direct_probe, direct_core_opt, direct_probe_opt, direct_scaler = _train_arm(
        "direct_xnor", data, payload, sampled_starts, "direct_xnor"
    )
    direct_checkpoint = {
        "model_state": _cpu_tree(direct_model.state_dict()),
        "probe_state": _cpu_tree(direct_probe.state_dict()),
        "core_optimizer_state": _cpu_tree(direct_core_opt.state_dict()),
        "probe_optimizer_state": _cpu_tree(direct_probe_opt.state_dict()),
        "scaler_state": (
            _cpu_tree(direct_scaler.state_dict())
            if direct_scaler is not None
            else None
        ),
    }
    del direct_model
    del direct_probe
    del direct_core_opt
    del direct_probe_opt
    del direct_scaler
    _release()

    projected, model, probe, core_optimizer, probe_optimizer, scaler = _train_arm(
        "shared_projected", data, payload, sampled_starts, "shared_projected"
    )
    direct_bpc = direct["final_validation"]["glim_bpc"]
    projected_bpc = projected["final_validation"]["glim_bpc"]
    bpc_delta = projected_bpc - direct_bpc
    direct_semantic = direct["final_prefix_dependency"]["prefix_dependency_bpc"]
    projected_semantic = projected["final_prefix_dependency"]["prefix_dependency_bpc"]
    semantic_delta = projected_semantic - direct_semantic
    parameter_ratio = projected["parameters"] / direct["parameters"]
    generation = projected["generation"]
    gates = {
        "bpc_cost": bpc_delta <= BPC_COST_GATE,
        "semantic_dependency_gain": semantic_delta >= SEMANTIC_GAIN_GATE,
        "repeat4": generation["repeat4"] <= REPEAT4_GATE,
        "cycle": generation["cycle"] <= CYCLE_GATE,
        "cross6": generation["cross6"] <= CROSS6_GATE,
        "unique": generation["unique"] >= UNIQUE_GATE,
        "parameter_budget": parameter_ratio <= PARAMETER_RATIO_GATE,
    }
    if all(gates.values()):
        verdict = "SHARED_PROJECTED_RELATION_PASS"
        selected = "shared_projected"
        next_step = (
            "GLIM3_24: test order-sensitive dual binding against the projected winner"
        )
        selected_checkpoint = {
            "model_state": model.state_dict(),
            "probe_state": probe.state_dict(),
            "core_optimizer_state": core_optimizer.state_dict(),
            "probe_optimizer_state": probe_optimizer.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
        }
    else:
        verdict = "DIRECT_RELATION_REMAINS_PARETO"
        selected = "direct_xnor"
        next_step = (
            "GLIM3_24: retain zero-parameter direct binding and challenge only its order code"
        )
        selected_checkpoint = direct_checkpoint

    projection_weight_ops = g21.N_CONTEXT_LAYERS * g21.BINARY_DIM * g21.BINARY_DIM
    projection_xnor_eligible = projection_weight_ops * g21.WORD_BITS
    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Does one shared binary projection improve the direct XNOR relation "
            "enough to justify its parameter and bit-operation cost?"
        ),
        "invariant": {
            "source": "GLIM3_22 direct-XNOR winner",
            "data": "same 50M corpus slice and vocabulary",
            "training_steps_per_arm": TRAIN_STEPS,
            "training_starts": "identical",
            "common_optimizer_state": "identical GLIM3_22 AdamW state",
            "new_projection_optimizer_state": "empty at step zero",
            "packed_rotor": "k16/q8/p8",
        },
        "branch": {
            "formula": (
                "R=SIGN(H) XNOR ROT(SIGN(M)); "
                "R'=Q6(R+2^-1*BITSLICE_LINEAR_SHARED(R)); "
                "H'=Q6(H+2^-3*READ*R')"
            ),
            "shared_projection_parameters": g21.BINARY_DIM * g21.BINARY_DIM,
            "parameter_ratio": float(parameter_ratio),
            "projected_weight_ops_per_token": projection_weight_ops,
            "projected_xnor_eligible_ops_per_token": projection_xnor_eligible,
            "actual_packed_projection_xnor": 0,
        },
        "direct": direct,
        "projected": projected,
        "paired_deltas": {
            "bpc_projected_minus_direct": float(bpc_delta),
            "prefix_dependency_projected_minus_direct": float(semantic_delta),
        },
        "gates": gates,
        "verdict": verdict,
        "selected": selected,
        "next": next_step,
        "claims": {
            "backward_calls_total": 2 * TRAIN_STEPS,
            "packed_output_binary_executed": True,
            "packed_core_executed": 0,
            "packed_relation_projection_executed": 0,
            "speed_superiority_claimed": False,
        },
    }
    checkpoint_payload = {
        "architecture": selected,
        **selected_checkpoint,
        "char2idx": data.char2idx,
        "result": result,
    }
    torch.save(checkpoint_payload, CHECKPOINT_PATH)
    _atomic_json_dump(result, RESULTS_PATH)
    print("\n" + "=" * 118)
    print("GLIM3 23 - SHARED PROJECTED RELATION CHALLENGE VERDICT")
    print("=" * 118)
    print(
        f"BPC direct={direct_bpc:.4f} projected={projected_bpc:.4f} "
        f"delta={bpc_delta:+.4f}"
    )
    print(
        f"prefix-dependency direct={direct_semantic:+.4f} "
        f"projected={projected_semantic:+.4f} delta={semantic_delta:+.4f}"
    )
    print(
        f"repeat4={generation['repeat4']:.4f} cycle={generation['cycle']:.4f} "
        f"cross6={generation['cross6']:.4f} unique={generation['unique']:.4f}"
    )
    print(
        f"parameter-ratio={parameter_ratio:.4f} "
        f"projection-sign-flip={projected['projection_sign_flip']:.4f}"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict} selected={selected}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    print(f"[SAVE] {CHECKPOINT_PATH}")
    return result


def main():
    print(f"[DEVICE] {g21.DEVICE} | AMP={g21.USE_AMP} dtype={g21.AMP_DTYPE}")
    print("[MODE] matched direct-XNOR vs one shared binary relation projection")
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    print(f"[PATH] checkpoint={SOURCE_CHECKPOINT_PATH}")
    data = g21.load_data()
    run(data)


if __name__ == "__main__":
    main()
