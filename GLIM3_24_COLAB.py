#!/usr/bin/env python3
"""GLIM3_24: zero-parameter order-sensitive XNOR relation challenge."""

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


CODE_VERSION = "GLIM3_24"
SOURCE_CHECKPOINT_PATH = os.environ.get(
    "GLIM3_24_SOURCE_CHECKPOINT",
    "/content/drive/MyDrive/glim3_23_relation_winner.pt",
)
RESULTS_PATH = os.environ.get(
    "GLIM3_24_RESULTS",
    "/content/drive/MyDrive/glim3_24_ordered_relation_results.json",
)
CHECKPOINT_PATH = os.environ.get(
    "GLIM3_24_CHECKPOINT",
    "/content/drive/MyDrive/glim3_24_relation_winner.pt",
)

TRAIN_STEPS = 250
EVAL_WINDOWS = 256
ORDER_WINDOWS = 64
ORDER_KEEP = 32
ORDER_SCORE = 16
BPC_COST_GATE = 0.015
PREFIX_RETENTION_GATE = -0.002
ORDER_GAIN_GATE = 0.002
REPEAT4_GATE = 0.10
CYCLE_GATE = 0.20
CROSS6_GATE = 0.10
UNIQUE_GATE = 0.30
SEED = g21.SEED


class CrossRoleXNORRelationLayer(g22.DirectXNORRelationLayer):
    """Bind opposite role halves with opposing rotations to encode direction."""

    def _horizon_bind(self, current, memory):
        current_sign = g21.hard_sign(current)
        memory_sign = g21.hard_sign(memory)
        bound = torch.empty_like(current_sign)
        half = self.horizon_dim // 2
        if self.horizon_dim % 2:
            raise AssertionError("cross-role binding requires even horizon width")
        for index, rotation in enumerate(g21.HORIZON_ROTATION_STEPS):
            start = index * self.horizon_dim
            middle = start + half
            end = start + self.horizon_dim
            current_left = current_sign[..., start:middle]
            current_right = current_sign[..., middle:end]
            memory_left = memory_sign[..., start:middle]
            memory_right = memory_sign[..., middle:end]
            # Opposite role halves and opposite rotations make F(current, memory)
            # distinct from F(memory, current) without parameters or extra XNORs.
            bound[..., start:middle] = current_left * torch.roll(
                memory_right, shifts=rotation, dims=-1
            )
            bound[..., middle:end] = current_right * torch.roll(
                memory_left, shifts=-rotation, dims=-1
            )
        return bound


def _atomic_json_dump(payload, path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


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


def _release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_source_payload(data):
    if not os.path.exists(SOURCE_CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"GLIM3_23 checkpoint not found: {SOURCE_CHECKPOINT_PATH}"
        )
    payload = g21._torch_load_checkpoint(SOURCE_CHECKPOINT_PATH)
    required = {
        "model_state",
        "probe_state",
        "core_optimizer_state",
        "probe_optimizer_state",
        "char2idx",
        "result",
        "architecture",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise KeyError(f"source checkpoint missing keys: {missing}")
    result = payload["result"]
    if result.get("code_version") != "GLIM3_23":
        raise AssertionError("24 must start from the exact GLIM3_23 checkpoint")
    if result.get("selected") != "direct_xnor":
        raise AssertionError("24 requires the registered zero-parameter direct winner")
    if payload.get("architecture") != "direct_xnor":
        raise AssertionError("checkpoint architecture is not direct_xnor")
    if payload["char2idx"] != data.char2idx:
        raise AssertionError("checkpoint and corpus vocabularies differ")
    return payload


def _replace_layers(model, layer_type):
    layers = []
    for base_layer in model.context_layers:
        layer = layer_type(model.dim).to(g21.DEVICE)
        layer.load_state_dict(base_layer.state_dict(), strict=True)
        layers.append(layer)
    model.context_layers = nn.ModuleList(layers)


def _build_arm(data, payload, architecture):
    torch.manual_seed(SEED + 24001)
    model = g21.GLIMBitWordLM(data.frame_table.to(g21.DEVICE)).to(g21.DEVICE)
    probe = g21.DetachedSemanticProbe(
        g21.BINARY_DIM, len(data.char2idx)
    ).to(g21.DEVICE)
    model.load_state_dict(payload["model_state"], strict=True)
    probe.load_state_dict(payload["probe_state"], strict=True)
    if architecture == "direct_xnor":
        _replace_layers(model, g22.DirectXNORRelationLayer)
    elif architecture == "cross_role_xnor":
        _replace_layers(model, CrossRoleXNORRelationLayer)
    else:
        raise ValueError(f"unknown architecture: {architecture}")
    return model, probe


def _make_optimizers(model, probe, payload):
    core_optimizer = torch.optim.AdamW(
        model.parameters(), lr=g21.CONTINUE_START_LR, weight_decay=0.01
    )
    probe_optimizer = torch.optim.AdamW(
        probe.parameters(), lr=g21.CONTINUE_START_LR, weight_decay=0.01
    )
    core_optimizer.load_state_dict(payload["core_optimizer_state"])
    probe_optimizer.load_state_dict(payload["probe_optimizer_state"])
    scaler = (
        torch.amp.GradScaler("cuda", enabled=g21.USE_SCALER)
        if g21.USE_SCALER
        else None
    )
    return core_optimizer, probe_optimizer, scaler


def _sample_training_starts(data):
    rng = np.random.default_rng(SEED + 24002)
    count = TRAIN_STEPS * g21.BATCH_SIZE
    indices = rng.choice(
        len(data.train_starts), size=count, replace=False, shuffle=True
    )
    return data.train_starts[indices]


def order_dependency(model, data):
    """Measure whether the same prefix symbols in reversed order change prediction."""

    rng = np.random.default_rng(SEED + 24003)
    indices = rng.choice(
        len(data.val_starts), size=ORDER_WINDOWS, replace=False, shuffle=False
    )
    starts = data.val_starts[indices]
    x, y = g21.pack_batch(starts, data.val_ids)
    reversed_prefix = x.clone()
    prefix_end = x.size(1) - ORDER_KEEP
    reversed_prefix[:, :prefix_end] = torch.flip(
        x[:, :prefix_end], dims=(1,)
    )
    model.eval()
    with torch.inference_mode():
        with g21.autocast_ctx():
            full_logits, full_states = model(x, return_states=True)
        with g21.autocast_ctx():
            reversed_logits, reversed_states = model(
                reversed_prefix, return_states=True
            )
        full_ce = g21.raw_cross_entropy(
            full_logits[:, -ORDER_SCORE:],
            y[:, -ORDER_SCORE:],
            reduction="mean",
        ).float()
        reversed_ce = g21.raw_cross_entropy(
            reversed_logits[:, -ORDER_SCORE:],
            y[:, -ORDER_SCORE:],
            reduction="mean",
        ).float()
        separation = (
            (full_states[:, -1] >= 0) != (reversed_states[:, -1] >= 0)
        ).float().mean()
    return {
        "windows": ORDER_WINDOWS,
        "prefix_keep": ORDER_KEEP,
        "score_tokens": ORDER_SCORE,
        "full_bpc": float(full_ce.item() / math.log(2)),
        "reversed_bpc": float(reversed_ce.item() / math.log(2)),
        "order_dependency_bpc": float(
            (reversed_ce - full_ce).item() / math.log(2)
        ),
        "final_state_hamming": float(separation.item()),
    }


def _train_arm(name, data, payload, sampled_starts, architecture):
    model, probe = _build_arm(data, payload, architecture)
    core_optimizer, probe_optimizer, scaler = _make_optimizers(
        model, probe, payload
    )
    initial_eval = g21.evaluate(
        model,
        probe,
        data.val_starts,
        data.val_ids,
        EVAL_WINDOWS,
        SEED + 24004,
    )
    initial_prefix = g22.prefix_dependency(model, data)
    initial_order = order_dependency(model, data)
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
                f"[24-TRAIN/{name}] {step}/{TRAIN_STEPS} "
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
        SEED + 24004,
    )
    final_prefix = g22.prefix_dependency(model, data)
    final_order = order_dependency(model, data)
    runs, generation = g21.packed_generation_set21(model, data, f"24-{name}")
    return {
        "name": name,
        "architecture": architecture,
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "initial_validation": initial_eval,
        "final_validation": final_eval,
        "initial_prefix_dependency": initial_prefix,
        "final_prefix_dependency": final_prefix,
        "initial_order_dependency": initial_order,
        "final_order_dependency": final_order,
        "generation": generation,
        "runs": runs,
        "history": history,
        "elapsed_seconds": float(elapsed),
    }, model, probe, core_optimizer, probe_optimizer, scaler


def run(data):
    payload = _load_source_payload(data)
    source_direct = payload["result"]["direct"]
    print(
        f"[SOURCE-24] {SOURCE_CHECKPOINT_PATH} "
        f"BPC={source_direct['final_validation']['glim_bpc']:.4f} "
        "strict-load=PASS vocab=PASS architecture=direct_xnor"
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

    ordered, model, probe, core_optimizer, probe_optimizer, scaler = _train_arm(
        "cross_role_xnor", data, payload, sampled_starts, "cross_role_xnor"
    )
    direct_bpc = direct["final_validation"]["glim_bpc"]
    ordered_bpc = ordered["final_validation"]["glim_bpc"]
    bpc_delta = ordered_bpc - direct_bpc
    direct_prefix = direct["final_prefix_dependency"]["prefix_dependency_bpc"]
    ordered_prefix = ordered["final_prefix_dependency"]["prefix_dependency_bpc"]
    prefix_delta = ordered_prefix - direct_prefix
    direct_order = direct["final_order_dependency"]["order_dependency_bpc"]
    ordered_order = ordered["final_order_dependency"]["order_dependency_bpc"]
    order_delta = ordered_order - direct_order
    generation = ordered["generation"]
    gates = {
        "bpc_cost": bpc_delta <= BPC_COST_GATE,
        "prefix_dependency_retained": prefix_delta >= PREFIX_RETENTION_GATE,
        "order_dependency_gain": order_delta >= ORDER_GAIN_GATE,
        "repeat4": generation["repeat4"] <= REPEAT4_GATE,
        "cycle": generation["cycle"] <= CYCLE_GATE,
        "cross6": generation["cross6"] <= CROSS6_GATE,
        "unique": generation["unique"] >= UNIQUE_GATE,
        "parameter_neutral": ordered["parameters"] == direct["parameters"],
    }
    if all(gates.values()):
        verdict = "ORDERED_CROSS_ROLE_RELATION_PASS"
        selected = "cross_role_xnor"
        next_step = (
            "GLIM3_25: run a 2k semantic-scaling checkpoint before any new operator"
        )
        long_horizon_recommendation = "RUN_2K_THEN_CONSIDER_5K"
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
            "GLIM3_25: reject static order rewiring and test event-selective relation write"
        )
        long_horizon_recommendation = "DO_NOT_SCALE_YET"
        selected_checkpoint = direct_checkpoint

    relation_xnor_ops = g21.N_CONTEXT_LAYERS * g21.BINARY_DIM
    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Can a parameter-free cross-role XNOR binding encode prefix order "
            "without sacrificing the direct relation's quality or stability?"
        ),
        "invariant": {
            "source": "GLIM3_23 selected direct-XNOR winner",
            "data": "same 50M corpus slice and vocabulary",
            "training_steps_per_arm": TRAIN_STEPS,
            "training_starts": "identical",
            "optimizer_state": "identical GLIM3_23 AdamW state",
            "packed_rotor": "k16/q8/p8",
        },
        "branch": {
            "formula": (
                "per horizon split C=(C0,C1), M=(M0,M1); "
                "R0=C0 XNOR ROT(+r,M1); R1=C1 XNOR ROT(-r,M0); "
                "H'=Q6(H+2^-3*READ*(R0,R1))"
            ),
            "new_parameters": 0,
            "xnor_eligible_ops_per_token": relation_xnor_ops,
            "actual_packed_relation_xnor": 0,
        },
        "direct": direct,
        "ordered": ordered,
        "paired_deltas": {
            "bpc_ordered_minus_direct": float(bpc_delta),
            "prefix_dependency_ordered_minus_direct": float(prefix_delta),
            "order_dependency_ordered_minus_direct": float(order_delta),
        },
        "gates": gates,
        "verdict": verdict,
        "selected": selected,
        "long_horizon_recommendation": long_horizon_recommendation,
        "next": next_step,
        "claims": {
            "backward_calls_total": 2 * TRAIN_STEPS,
            "packed_output_binary_executed": True,
            "packed_core_executed": 0,
            "packed_relation_xnor_executed": 0,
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
    print("GLIM3 24 - ORDER-SENSITIVE XNOR RELATION VERDICT")
    print("=" * 118)
    print(
        f"BPC direct={direct_bpc:.4f} ordered={ordered_bpc:.4f} "
        f"delta={bpc_delta:+.4f}"
    )
    print(
        f"prefix-dependency direct={direct_prefix:+.4f} "
        f"ordered={ordered_prefix:+.4f} delta={prefix_delta:+.4f}"
    )
    print(
        f"order-dependency direct={direct_order:+.4f} "
        f"ordered={ordered_order:+.4f} delta={order_delta:+.4f}"
    )
    print(
        f"repeat4={generation['repeat4']:.4f} cycle={generation['cycle']:.4f} "
        f"cross6={generation['cross6']:.4f} unique={generation['unique']:.4f}"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict} selected={selected}")
    print(f"[LONG] {long_horizon_recommendation}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    print(f"[SAVE] {CHECKPOINT_PATH}")
    return result


def main():
    print(f"[DEVICE] {g21.DEVICE} | AMP={g21.USE_AMP} dtype={g21.AMP_DTYPE}")
    print("[MODE] matched direct-XNOR vs zero-parameter cross-role order binding")
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    print(f"[PATH] checkpoint={SOURCE_CHECKPOINT_PATH}")
    data = g21.load_data()
    run(data)


if __name__ == "__main__":
    main()
