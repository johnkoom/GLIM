#!/usr/bin/env python3
"""GLIM3_30: 2k scaling run for the short-horizon XNOR relation winner."""

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

import GLIM3_21_COLAB as g21
import GLIM3_22_COLAB as g22
import GLIM3_24_COLAB as g24
import GLIM3_28_COLAB as g28


CODE_VERSION = "GLIM3_30"
SOURCE_CHECKPOINT_PATH = os.environ.get(
    "GLIM3_30_SOURCE_CHECKPOINT",
    "/content/drive/MyDrive/glim3_29_relation_winner.pt",
)
RESULTS_PATH = os.environ.get(
    "GLIM3_30_RESULTS",
    "/content/drive/MyDrive/glim3_30_short_relation_2k_results.json",
)
CHECKPOINT_TEMPLATE = os.environ.get(
    "GLIM3_30_CHECKPOINT_TEMPLATE",
    "/content/drive/MyDrive/glim3_30_short_relation_step{step}.pt",
)

TRAIN_STEPS = 2000
CHECKPOINT_STEPS = (500, 1000, 2000)
MID_EVAL_WINDOWS = 256
FINAL_EVAL_WINDOWS = 1024
ACTIVE_HORIZONS = (4, 16)
BPC_GAIN_GATE = 0.05
PREFIX_DROP_GATE = 0.01
ORDER_DROP_GATE = 0.005
REPEAT4_GATE = 0.10
CYCLE_GATE = 0.20
CROSS6_GATE = 0.10
UNIQUE_GATE = 0.30
CATASTROPHIC_REPEAT = 0.30
CATASTROPHIC_CYCLE = 0.40
SEED = g21.SEED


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
            f"GLIM3_29 checkpoint not found: {SOURCE_CHECKPOINT_PATH}"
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
    if result.get("code_version") != "GLIM3_29":
        raise AssertionError("30 must start from the exact GLIM3_29 checkpoint")
    if result.get("verdict") != "SHORT_HORIZON_RELATION_PASS":
        raise AssertionError("30 requires the registered GLIM3_29 pass")
    if result.get("selected") != "short_horizon_xnor":
        raise AssertionError("GLIM3_29 did not select short_horizon_xnor")
    if payload.get("architecture") != "short_horizon_xnor":
        raise AssertionError("checkpoint architecture is not short_horizon_xnor")
    if payload["char2idx"] != data.char2idx:
        raise AssertionError("checkpoint and corpus vocabularies differ")
    return payload


def _build_model(data, payload):
    torch.manual_seed(SEED + 30001)
    model = g21.GLIMBitWordLM(data.frame_table.to(g21.DEVICE)).to(g21.DEVICE)
    probe = g21.DetachedSemanticProbe(
        g21.BINARY_DIM, len(data.char2idx)
    ).to(g21.DEVICE)
    model.load_state_dict(payload["model_state"], strict=True)
    probe.load_state_dict(payload["probe_state"], strict=True)
    layers = []
    for base_layer in model.context_layers:
        layer = g28.MaskedXNORRelationLayer(
            model.dim, ACTIVE_HORIZONS
        ).to(g21.DEVICE)
        layer.load_state_dict(base_layer.state_dict(), strict=True)
        layers.append(layer)
    model.context_layers = nn.ModuleList(layers)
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
    scaler_state = payload.get("scaler_state")
    if scaler is not None and scaler_state is not None:
        scaler.load_state_dict(scaler_state)
    return core_optimizer, probe_optimizer, scaler


def _sample_training_starts(data):
    rng = np.random.default_rng(SEED + 30002)
    count = TRAIN_STEPS * g21.BATCH_SIZE
    indices = rng.choice(
        len(data.train_starts), size=count, replace=False, shuffle=True
    )
    return data.train_starts[indices]


def _measure(model, probe, data, step):
    windows = FINAL_EVAL_WINDOWS if step == TRAIN_STEPS else MID_EVAL_WINDOWS
    model.eval()
    probe.eval()
    validation = g21.evaluate(
        model,
        probe,
        data.val_starts,
        data.val_ids,
        windows,
        SEED + 30003,
    )
    prefix = g22.prefix_dependency(model, data)
    order = g24.order_dependency(model, data)
    runs, generation = g21.packed_generation_set21(model, data, f"30-{step}")
    return {
        "step": step,
        "validation": validation,
        "prefix_dependency": prefix,
        "order_dependency": order,
        "generation": generation,
        "runs": runs,
    }


def _save_checkpoint(
    step,
    model,
    probe,
    core_optimizer,
    probe_optimizer,
    scaler,
    data,
    source_result,
    checkpoints,
    history,
):
    path = CHECKPOINT_TEMPLATE.format(step=step)
    payload = {
        "architecture": "short_horizon_xnor",
        "model_state": model.state_dict(),
        "probe_state": probe.state_dict(),
        "core_optimizer_state": core_optimizer.state_dict(),
        "probe_optimizer_state": probe_optimizer.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "char2idx": data.char2idx,
        "step": step,
        "source_result": source_result,
        "checkpoints": checkpoints,
        "history": history,
    }
    torch.save(payload, path)
    return path


def run(data):
    payload = _load_source_payload(data)
    source_result = payload["result"]
    source_candidate = source_result["candidate"]
    source_bpc = source_candidate["final_validation"]["glim_bpc"]
    source_prefix = source_candidate["final_prefix_dependency"][
        "prefix_dependency_bpc"
    ]
    source_order = source_candidate["final_order_dependency"][
        "order_dependency_bpc"
    ]
    print(
        f"[SOURCE-30] {SOURCE_CHECKPOINT_PATH} BPC={source_bpc:.4f} "
        f"prefix={source_prefix:+.4f} order={source_order:+.4f} "
        "strict-load=PASS architecture=short_horizon_xnor"
    )
    model, probe = _build_model(data, payload)
    core_optimizer, probe_optimizer, scaler = _make_optimizers(
        model, probe, payload
    )
    sampled_starts = _sample_training_starts(data)
    history = []
    checkpoints = []
    saved_paths = []
    stopped_early = False
    started = time.perf_counter()

    model.train()
    probe.train()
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
            raise FloatingPointError(f"non-finite loss at step {step}")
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
            raise FloatingPointError(f"non-finite gradient at step {step}")
        g21.clamp_binary_latents(model)

        if step == 1 or step % 10 == 0:
            history.append(
                {
                    "step": step,
                    "core_loss": float(core_loss.item()),
                    "probe_loss": float(probe_loss.item()),
                    "core_grad": float(core_grad),
                    "probe_grad": float(probe_grad),
                    "core_lr": float(core_lr),
                    "probe_lr": float(probe_lr),
                }
            )
        if step == 1 or step % 100 == 0:
            elapsed = time.perf_counter() - started
            rate = step / max(elapsed, 1e-6)
            eta_minutes = (TRAIN_STEPS - step) / max(rate, 1e-6) / 60
            print(
                f"[30-TRAIN] {step}/{TRAIN_STEPS} core={core_loss.item():.4f} "
                f"probe={probe_loss.item():.4f} grad={float(core_grad):.3f} "
                f"lr={core_lr:.2e} ETA={eta_minutes:.1f}m"
            )

        if step in CHECKPOINT_STEPS:
            checkpoint = _measure(model, probe, data, step)
            checkpoints.append(checkpoint)
            path = _save_checkpoint(
                step,
                model,
                probe,
                core_optimizer,
                probe_optimizer,
                scaler,
                data,
                source_result,
                checkpoints,
                history,
            )
            saved_paths.append(path)
            validation = checkpoint["validation"]
            prefix = checkpoint["prefix_dependency"]["prefix_dependency_bpc"]
            order = checkpoint["order_dependency"]["order_dependency_bpc"]
            generation = checkpoint["generation"]
            print(
                f"[30-CHECK/{step}] BPC={validation['glim_bpc']:.4f} "
                f"prefix={prefix:+.4f} order={order:+.4f} "
                f"repeat4={generation['repeat4']:.4f} cycle={generation['cycle']:.4f}"
            )
            partial = {
                "code_version": CODE_VERSION,
                "status": "RUNNING" if step < TRAIN_STEPS else "MEASURED",
                "source_bpc": source_bpc,
                "source_prefix": source_prefix,
                "source_order": source_order,
                "checkpoints": checkpoints,
                "saved_checkpoints": saved_paths,
                "history": history,
            }
            _atomic_json_dump(partial, RESULTS_PATH)
            if step < TRAIN_STEPS and (
                generation["repeat4"] > CATASTROPHIC_REPEAT
                or generation["cycle"] > CATASTROPHIC_CYCLE
            ):
                print(f"[30-EARLY-STOP] catastrophic orbit at step {step}")
                stopped_early = True
                break
            model.train()
            probe.train()

    elapsed = time.perf_counter() - started
    final = checkpoints[-1]
    final_step = final["step"]
    final_bpc = final["validation"]["glim_bpc"]
    final_prefix = final["prefix_dependency"]["prefix_dependency_bpc"]
    final_order = final["order_dependency"]["order_dependency_bpc"]
    generation = final["generation"]
    gates = {
        "completed_2k": final_step == TRAIN_STEPS and not stopped_early,
        "bpc_gain": source_bpc - final_bpc >= BPC_GAIN_GATE,
        "prefix_retained": final_prefix >= source_prefix - PREFIX_DROP_GATE,
        "order_retained": final_order >= source_order - ORDER_DROP_GATE,
        "repeat4": generation["repeat4"] <= REPEAT4_GATE,
        "cycle": generation["cycle"] <= CYCLE_GATE,
        "cross6": generation["cross6"] <= CROSS6_GATE,
        "unique": generation["unique"] >= UNIQUE_GATE,
    }
    if all(gates.values()):
        verdict = "SHORT_HORIZON_RELATION_2K_PASS"
        next_step = "consider GLIM3_31 at 5k; do not jump directly to 20k"
        long_horizon_recommendation = "CONSIDER_5K"
    elif stopped_early:
        verdict = "SHORT_HORIZON_RELATION_ORBIT_COLLAPSE"
        next_step = "return to the last non-collapsed GLIM3_30 checkpoint"
        long_horizon_recommendation = "STOP_SCALING"
    else:
        verdict = "SHORT_HORIZON_RELATION_2K_FAIL"
        next_step = "close this scaling branch and analyze the failed gate"
        long_horizon_recommendation = "STOP_SCALING"

    relation_xnor_ops = int(
        g21.N_CONTEXT_LAYERS
        * g21.BINARY_DIM
        * len(ACTIVE_HORIZONS)
        / len(g21.TIME_HORIZONS)
    )
    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Does the parameter/state-neutral 4/16-horizon XNOR relation keep "
            "its language, prefix, order, and repetition advantages over 2k steps?"
        ),
        "invariant": {
            "source": "GLIM3_29 short-horizon relation winner",
            "data": "same 50M corpus slice and vocabulary",
            "training_steps": TRAIN_STEPS,
            "checkpoint_steps": list(CHECKPOINT_STEPS),
            "architecture_changes": 0,
            "new_parameters": 0,
            "new_state_bits_per_stream": 0,
        },
        "source": {
            "bpc": float(source_bpc),
            "prefix_dependency_bpc": float(source_prefix),
            "order_dependency_bpc": float(source_order),
            "generation": source_candidate["generation"],
        },
        "checkpoints": checkpoints,
        "saved_checkpoints": saved_paths,
        "history": history,
        "elapsed_seconds": float(elapsed),
        "stopped_early": stopped_early,
        "branch": {
            "active_horizons": list(ACTIVE_HORIZONS),
            "relation_xnor_eligible_ops_per_token": relation_xnor_ops,
            "actual_packed_relation_xnor": 0,
        },
        "gates": gates,
        "verdict": verdict,
        "long_horizon_recommendation": long_horizon_recommendation,
        "next": next_step,
        "claims": {
            "backward_calls": final_step,
            "packed_output_binary_executed": True,
            "packed_core_executed": 0,
            "packed_relation_xnor_executed": 0,
            "speed_superiority_claimed": False,
        },
    }
    _atomic_json_dump(result, RESULTS_PATH)
    print("\n" + "=" * 118)
    print("GLIM3 30 - SHORT-HORIZON RELATION 2K SCALING VERDICT")
    print("=" * 118)
    print(
        f"BPC {source_bpc:.4f}->{final_bpc:.4f} "
        f"gain={source_bpc - final_bpc:+.4f} step={final_step}"
    )
    print(
        f"prefix {source_prefix:+.4f}->{final_prefix:+.4f} | "
        f"order {source_order:+.4f}->{final_order:+.4f}"
    )
    print(
        f"repeat4={generation['repeat4']:.4f} cycle={generation['cycle']:.4f} "
        f"cross6={generation['cross6']:.4f} unique={generation['unique']:.4f}"
    )
    print(
        f"relation-XNOR eligible={relation_xnor_ops}/tok executed-packed=0 | "
        "new-state=0 new-parameters=0"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict}")
    print(f"[LONG] {long_horizon_recommendation}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    for path in saved_paths:
        print(f"[SAVE] {path}")
    return result


def main():
    print(f"[DEVICE] {g21.DEVICE} | AMP={g21.USE_AMP} dtype={g21.AMP_DTYPE}")
    print("[MODE] 2k scaling of the fixed GLIM3_29 short-horizon relation winner")
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    print(f"[PATH] checkpoint={SOURCE_CHECKPOINT_PATH}")
    data = g21.load_data()
    run(data)


if __name__ == "__main__":
    main()
