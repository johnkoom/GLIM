#!/usr/bin/env python3
"""GLIM3_22: direct XNOR semantic-relation binding with a matched control."""

import gc
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

import GLIM3_21_COLAB as g21


CODE_VERSION = "GLIM3_22"
SOURCE_CHECKPOINT_PATH = os.environ.get(
    "GLIM3_22_SOURCE_CHECKPOINT",
    "/content/drive/MyDrive/glim3_20_teacher_packed.pt",
)
RESULTS_PATH = os.environ.get(
    "GLIM3_22_RESULTS",
    "/content/drive/MyDrive/glim3_22_direct_relation_results.json",
)
CHECKPOINT_PATH = os.environ.get(
    "GLIM3_22_CHECKPOINT",
    "/content/drive/MyDrive/glim3_22_direct_relation.pt",
)

TRAIN_STEPS = 250
EVAL_WINDOWS = 256
PREFIX_WINDOWS = 64
PREFIX_KEEP = 32
PREFIX_SCORE = 16
RELATION_SCALE = 1.0 / 8.0
SEMANTIC_GAIN_GATE = 0.002
BPC_COST_GATE = 0.02
REPEAT4_GATE = 0.10
CYCLE_GATE = 0.20
CROSS6_GATE = 0.10
UNIQUE_GATE = 0.30
SEED = g21.SEED


class DirectXNORRelationLayer(g21.GLIMBitMeasureLayer):
    """Bind current and remembered signs with only XNOR, rotate, gate, and add."""

    def _horizon_bind(self, current, memory):
        current_sign = g21.hard_sign(current)
        memory_sign = g21.hard_sign(memory)
        bound = torch.empty_like(current_sign)
        for index, rotation in enumerate(g21.HORIZON_ROTATION_STEPS):
            start = index * self.horizon_dim
            end = start + self.horizon_dim
            remembered = torch.roll(
                memory_sign[..., start:end], shifts=rotation, dims=-1
            )
            # Bipolar multiplication is XNOR. Each horizon keeps its own role phase.
            bound[..., start:end] = current_sign[..., start:end] * remembered
        return bound

    def _apply_context(self, current, memory):
        updated, read_gate = super()._apply_context(current, memory)
        relation = self._horizon_bind(current, memory)
        binary_read = (g21.hard_sign(read_gate - 0.5) + 1.0) * 0.5
        updated = g21.fixed_word(
            updated + RELATION_SCALE * binary_read * relation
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
        raise FileNotFoundError(f"GLIM3_20 checkpoint not found: {SOURCE_CHECKPOINT_PATH}")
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
    if payload["result"].get("code_version") != "GLIM3_20":
        raise AssertionError("22 must start from the exact GLIM3_20 anchor")
    if payload["char2idx"] != data.char2idx:
        raise AssertionError("checkpoint and corpus vocabularies differ")
    source_eval = payload["result"].get("final_validation")
    if not source_eval or int(source_eval.get("windows", 0)) != 1024:
        raise AssertionError("source lacks the registered 1024-window validation")
    if abs(float(source_eval["glim_bpc"]) - 4.171302470469987) > 1e-6:
        raise AssertionError("source BPC is not the GLIM3_20 anchor")
    return payload


def _build_arm(data, payload, relation_enabled):
    torch.manual_seed(SEED + 22001)
    model = g21.GLIMBitWordLM(data.frame_table.to(g21.DEVICE)).to(g21.DEVICE)
    if relation_enabled:
        relation_layers = []
        for base_layer in model.context_layers:
            relation_layer = DirectXNORRelationLayer(model.dim).to(g21.DEVICE)
            relation_layer.load_state_dict(base_layer.state_dict(), strict=True)
            relation_layers.append(relation_layer)
        model.context_layers = nn.ModuleList(relation_layers)
    probe = g21.DetachedSemanticProbe(
        g21.BINARY_DIM, len(data.char2idx)
    ).to(g21.DEVICE)
    model.load_state_dict(payload["model_state"], strict=True)
    probe.load_state_dict(payload["probe_state"], strict=True)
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
    rng = np.random.default_rng(SEED + 21001)
    count = TRAIN_STEPS * g21.BATCH_SIZE
    indices = rng.choice(
        len(data.train_starts), size=count, replace=False, shuffle=True
    )
    return data.train_starts[indices]


def prefix_dependency(model, data):
    rng = np.random.default_rng(SEED + 22002)
    indices = rng.choice(
        len(data.val_starts), size=PREFIX_WINDOWS, replace=False, shuffle=False
    )
    starts = data.val_starts[indices]
    x, y = g21.pack_batch(starts, data.val_ids)
    swapped = x.clone()
    prefix_end = x.size(1) - PREFIX_KEEP
    swapped[:, :prefix_end] = torch.roll(x, shifts=1, dims=0)[:, :prefix_end]
    model.eval()
    with torch.inference_mode():
        with g21.autocast_ctx():
            full_logits, full_states = model(x, return_states=True)
        with g21.autocast_ctx():
            swap_logits, swap_states = model(swapped, return_states=True)
        full_ce = g21.raw_cross_entropy(
            full_logits[:, -PREFIX_SCORE:],
            y[:, -PREFIX_SCORE:],
            reduction="mean",
        ).float()
        swap_ce = g21.raw_cross_entropy(
            swap_logits[:, -PREFIX_SCORE:],
            y[:, -PREFIX_SCORE:],
            reduction="mean",
        ).float()
        separation = (
            (full_states[:, -1] >= 0) != (swap_states[:, -1] >= 0)
        ).float().mean()
    return {
        "windows": PREFIX_WINDOWS,
        "prefix_keep": PREFIX_KEEP,
        "score_tokens": PREFIX_SCORE,
        "full_bpc": float(full_ce.item() / math.log(2)),
        "swapped_bpc": float(swap_ce.item() / math.log(2)),
        "prefix_dependency_bpc": float((swap_ce - full_ce).item() / math.log(2)),
        "final_state_hamming": float(separation.item()),
    }


def _train_arm(name, data, payload, sampled_starts, relation_enabled):
    model, probe = _build_arm(data, payload, relation_enabled)
    core_optimizer, probe_optimizer, scaler = _make_optimizers(
        model, probe, payload
    )
    initial_eval = g21.evaluate(
        model,
        probe,
        data.val_starts,
        data.val_ids,
        EVAL_WINDOWS,
        SEED + 22003,
    )
    initial_prefix = prefix_dependency(model, data)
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
                f"[22-TRAIN/{name}] {step}/{TRAIN_STEPS} "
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
        SEED + 22003,
    )
    final_prefix = prefix_dependency(model, data)
    runs, generation = g21.packed_generation_set21(model, data, f"22-{name}")
    return {
        "name": name,
        "relation_enabled": relation_enabled,
        "initial_validation": initial_eval,
        "final_validation": final_eval,
        "initial_prefix_dependency": initial_prefix,
        "final_prefix_dependency": final_prefix,
        "generation": generation,
        "runs": runs,
        "history": history,
        "elapsed_seconds": float(elapsed),
    }, model, probe, core_optimizer, probe_optimizer, scaler


def run(data):
    payload = _load_source_payload(data)
    source_eval = payload["result"]["final_validation"]
    print(
        f"[SOURCE-22] {SOURCE_CHECKPOINT_PATH} BPC={source_eval['glim_bpc']:.4f} "
        "strict-load=PASS vocab=PASS"
    )
    sampled_starts = _sample_training_starts(data)

    control, control_model, control_probe, control_core_opt, control_probe_opt, control_scaler = _train_arm(
        "control", data, payload, sampled_starts, relation_enabled=False
    )
    del control_model
    del control_probe
    del control_core_opt
    del control_probe_opt
    del control_scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    candidate, model, probe, core_optimizer, probe_optimizer, scaler = _train_arm(
        "direct_xnor", data, payload, sampled_starts, relation_enabled=True
    )
    control_bpc = control["final_validation"]["glim_bpc"]
    candidate_bpc = candidate["final_validation"]["glim_bpc"]
    bpc_delta = candidate_bpc - control_bpc
    control_semantic = control["final_prefix_dependency"]["prefix_dependency_bpc"]
    candidate_semantic = candidate["final_prefix_dependency"]["prefix_dependency_bpc"]
    semantic_delta = candidate_semantic - control_semantic
    generation = candidate["generation"]
    gates = {
        "bpc_cost": bpc_delta <= BPC_COST_GATE,
        "semantic_dependency_gain": semantic_delta >= SEMANTIC_GAIN_GATE,
        "repeat4": generation["repeat4"] <= REPEAT4_GATE,
        "cycle": generation["cycle"] <= CYCLE_GATE,
        "cross6": generation["cross6"] <= CROSS6_GATE,
        "unique": generation["unique"] >= UNIQUE_GATE,
        "parameter_neutral": True,
    }
    if all(gates.values()):
        verdict = "DIRECT_XNOR_RELATION_PASS"
        next_step = "GLIM3_23: challenge direct binding against a shared projected binding"
    elif semantic_delta >= SEMANTIC_GAIN_GATE and not gates["bpc_cost"]:
        verdict = "DIRECT_XNOR_RELATION_TRADEOFF"
        next_step = "GLIM3_23: project the relation before the residual to reduce coordinate damage"
    else:
        verdict = "DIRECT_XNOR_RELATION_INERT"
        next_step = "GLIM3_23: add one shared binary relation projection; do not tune direct scale"

    relation_xnor_ops = g21.N_CONTEXT_LAYERS * g21.BINARY_DIM
    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Does a parameter-free per-layer XNOR binding between the current "
            "six-bit semantic word and rotated memory improve long-context dependence?"
        ),
        "invariant": {
            "source": "GLIM3_20",
            "data": "same 50M corpus slice and vocabulary",
            "training_steps_per_arm": TRAIN_STEPS,
            "training_starts": "identical",
            "optimizer_state": "identical GLIM3_20 AdamW state",
            "packed_rotor": "k16/q8/p8",
        },
        "branch": {
            "formula": "R=SIGN(H) XNOR ROT_HORIZON(SIGN(M)); H'=Q6(H+2^-3*READ*R)",
            "new_parameters": 0,
            "xnor_eligible_ops_per_token": relation_xnor_ops,
            "actual_packed_relation_xnor": 0,
        },
        "control": control,
        "candidate": candidate,
        "paired_deltas": {
            "bpc": float(bpc_delta),
            "prefix_dependency_bpc": float(semantic_delta),
        },
        "gates": gates,
        "verdict": verdict,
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
        "model_state": model.state_dict(),
        "probe_state": probe.state_dict(),
        "core_optimizer_state": core_optimizer.state_dict(),
        "probe_optimizer_state": probe_optimizer.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "char2idx": data.char2idx,
        "result": result,
    }
    torch.save(checkpoint_payload, CHECKPOINT_PATH)
    _atomic_json_dump(result, RESULTS_PATH)
    print("\n" + "=" * 118)
    print("GLIM3 22 - DIRECT XNOR SEMANTIC RELATION VERDICT")
    print("=" * 118)
    print(
        f"BPC control={control_bpc:.4f} candidate={candidate_bpc:.4f} "
        f"delta={bpc_delta:+.4f}"
    )
    print(
        f"prefix-dependency control={control_semantic:+.4f} "
        f"candidate={candidate_semantic:+.4f} delta={semantic_delta:+.4f}"
    )
    print(
        f"repeat4={generation['repeat4']:.4f} cycle={generation['cycle']:.4f} "
        f"cross6={generation['cross6']:.4f} unique={generation['unique']:.4f}"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    print(f"[SAVE] {CHECKPOINT_PATH}")
    return result


def main():
    print(f"[DEVICE] {g21.DEVICE} | AMP={g21.USE_AMP} dtype={g21.AMP_DTYPE}")
    print("[MODE] matched 250-step control vs direct XNOR semantic relation")
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    print(f"[PATH] checkpoint={SOURCE_CHECKPOINT_PATH}")
    data = g21.load_data()
    run(data)


if __name__ == "__main__":
    main()
