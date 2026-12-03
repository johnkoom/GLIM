#!/usr/bin/env python3
"""GLIM3_31: extend the fixed short-horizon XNOR relation from 2k to 5k."""

import json
import os
import time

import numpy as np
import torch

import GLIM3_21_COLAB as g21
import GLIM3_22_COLAB as g22
import GLIM3_24_COLAB as g24
import GLIM3_30_COLAB as g30


CODE_VERSION = "GLIM3_31"
SOURCE_CHECKPOINT_PATH = os.environ.get(
    "GLIM3_31_SOURCE_CHECKPOINT",
    "/content/drive/MyDrive/glim3_30_short_relation_step2000.pt",
)
SOURCE_RESULTS_PATH = os.environ.get(
    "GLIM3_31_SOURCE_RESULTS",
    "/content/drive/MyDrive/glim3_30_short_relation_2k_results.json",
)
RESULTS_PATH = os.environ.get(
    "GLIM3_31_RESULTS",
    "/content/drive/MyDrive/glim3_31_short_relation_5k_results.json",
)
CHECKPOINT_TEMPLATE = os.environ.get(
    "GLIM3_31_CHECKPOINT_TEMPLATE",
    "/content/drive/MyDrive/glim3_31_short_relation_step{step}.pt",
)

SOURCE_TOTAL_STEPS = 2_000
TOTAL_STEPS = 5_000
ADDITIONAL_STEPS = TOTAL_STEPS - SOURCE_TOTAL_STEPS
CHECKPOINT_TOTAL_STEPS = (2_500, 3_500, 5_000)
MID_EVAL_WINDOWS = 256
FINAL_EVAL_WINDOWS = 1_024
ACTIVE_HORIZONS = (4, 16)
LONG_LR = 1.0e-5

BPC_GAIN_GATE = 0.04
PREFIX_DROP_GATE = 0.015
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


def _load_json(path):
    with open(path, "r", encoding="utf-8") as input_file:
        return json.load(input_file)


def _metric_close(left, right, tolerance=1e-8):
    return abs(float(left) - float(right)) <= tolerance


def _load_source(data):
    if not os.path.exists(SOURCE_CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"GLIM3_30 step-2000 checkpoint not found: {SOURCE_CHECKPOINT_PATH}"
        )
    if not os.path.exists(SOURCE_RESULTS_PATH):
        raise FileNotFoundError(
            f"GLIM3_30 result not found: {SOURCE_RESULTS_PATH}"
        )

    payload = g21._torch_load_checkpoint(SOURCE_CHECKPOINT_PATH)
    result = _load_json(SOURCE_RESULTS_PATH)
    required = {
        "model_state",
        "probe_state",
        "core_optimizer_state",
        "probe_optimizer_state",
        "char2idx",
        "architecture",
        "step",
        "checkpoints",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise KeyError(f"source checkpoint missing keys: {missing}")
    if result.get("code_version") != "GLIM3_30":
        raise AssertionError("31 requires the registered GLIM3_30 result")
    if result.get("verdict") != "SHORT_HORIZON_RELATION_2K_PASS":
        raise AssertionError("31 requires the GLIM3_30 2k pass")
    if result.get("long_horizon_recommendation") != "CONSIDER_5K":
        raise AssertionError("GLIM3_30 did not authorize a 5k run")
    if payload.get("architecture") != "short_horizon_xnor":
        raise AssertionError("source architecture is not short_horizon_xnor")
    if int(payload.get("step", -1)) != SOURCE_TOTAL_STEPS:
        raise AssertionError("source checkpoint is not step 2000")
    if payload["char2idx"] != data.char2idx:
        raise AssertionError("checkpoint and corpus vocabularies differ")
    if tuple(result["branch"]["active_horizons"]) != ACTIVE_HORIZONS:
        raise AssertionError("source active horizons changed")

    result_final = result["checkpoints"][-1]
    checkpoint_final = payload["checkpoints"][-1]
    if int(result_final["step"]) != SOURCE_TOTAL_STEPS:
        raise AssertionError("result final checkpoint is not step 2000")
    if int(checkpoint_final["step"]) != SOURCE_TOTAL_STEPS:
        raise AssertionError("checkpoint history does not end at step 2000")
    comparisons = (
        (
            result_final["validation"]["glim_bpc"],
            checkpoint_final["validation"]["glim_bpc"],
        ),
        (
            result_final["prefix_dependency"]["prefix_dependency_bpc"],
            checkpoint_final["prefix_dependency"]["prefix_dependency_bpc"],
        ),
        (
            result_final["order_dependency"]["order_dependency_bpc"],
            checkpoint_final["order_dependency"]["order_dependency_bpc"],
        ),
    )
    if not all(_metric_close(left, right) for left, right in comparisons):
        raise AssertionError("checkpoint and result metrics disagree")
    return payload, result, result_final


def _build_model_and_optimizers(data, payload):
    model, probe = g30._build_model(data, payload)
    core_optimizer, probe_optimizer, scaler = g30._make_optimizers(
        model, probe, payload
    )
    loaded_lrs = [
        float(group["lr"])
        for optimizer in (core_optimizer, probe_optimizer)
        for group in optimizer.param_groups
    ]
    if any(abs(learning_rate - LONG_LR) > 1e-10 for learning_rate in loaded_lrs):
        raise AssertionError(
            f"source optimizer did not finish at registered LR: {loaded_lrs}"
        )
    for optimizer in (core_optimizer, probe_optimizer):
        for group in optimizer.param_groups:
            group["lr"] = LONG_LR
    return model, probe, core_optimizer, probe_optimizer, scaler


def _sample_new_training_starts(data):
    population = len(data.train_starts)
    used_count = SOURCE_TOTAL_STEPS * g21.BATCH_SIZE
    new_count = ADDITIONAL_STEPS * g21.BATCH_SIZE
    if used_count + new_count > population:
        raise ValueError("5k continuation exceeds the unique training-start pool")

    source_rng = np.random.default_rng(SEED + 30002)
    used_indices = source_rng.choice(
        population, size=used_count, replace=False, shuffle=True
    )
    available_mask = np.ones(population, dtype=np.bool_)
    available_mask[used_indices] = False
    available_indices = np.flatnonzero(available_mask)
    continuation_rng = np.random.default_rng(SEED + 31002)
    selected_positions = continuation_rng.choice(
        len(available_indices), size=new_count, replace=False, shuffle=True
    )
    selected_indices = available_indices[selected_positions]
    overlap = int(np.intersect1d(used_indices, selected_indices).size)
    if overlap != 0:
        raise AssertionError(f"31 reused {overlap} GLIM3_30 training starts")
    return data.train_starts[selected_indices], overlap


def _measure(model, probe, data, total_step):
    windows = (
        FINAL_EVAL_WINDOWS
        if total_step == TOTAL_STEPS
        else MID_EVAL_WINDOWS
    )
    model.eval()
    probe.eval()
    validation = g21.evaluate(
        model,
        probe,
        data.val_starts,
        data.val_ids,
        windows,
        SEED + 31003,
    )
    prefix = g22.prefix_dependency(model, data)
    order = g24.order_dependency(model, data)
    runs, generation = g21.packed_generation_set21(
        model, data, f"31-{total_step}"
    )
    return {
        "step": total_step,
        "validation": validation,
        "prefix_dependency": prefix,
        "order_dependency": order,
        "generation": generation,
        "runs": runs,
    }


def _save_checkpoint(
    total_step,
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
    path = CHECKPOINT_TEMPLATE.format(step=total_step)
    payload = {
        "code_version": CODE_VERSION,
        "architecture": "short_horizon_xnor",
        "model_state": model.state_dict(),
        "probe_state": probe.state_dict(),
        "core_optimizer_state": core_optimizer.state_dict(),
        "probe_optimizer_state": probe_optimizer.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "char2idx": data.char2idx,
        "step": total_step,
        "source_result": source_result,
        "checkpoints": checkpoints,
        "history": history,
    }
    torch.save(payload, path)
    return path


def run(data):
    payload, source_result, source_final = _load_source(data)
    source_bpc = float(source_final["validation"]["glim_bpc"])
    source_prefix = float(
        source_final["prefix_dependency"]["prefix_dependency_bpc"]
    )
    source_order = float(
        source_final["order_dependency"]["order_dependency_bpc"]
    )
    source_generation = source_final["generation"]
    print(
        f"[SOURCE-31] {SOURCE_CHECKPOINT_PATH} BPC={source_bpc:.4f} "
        f"prefix={source_prefix:+.4f} order={source_order:+.4f} "
        f"repeat4={source_generation['repeat4']:.4f} strict-load=PASS"
    )

    (
        model,
        probe,
        core_optimizer,
        probe_optimizer,
        scaler,
    ) = _build_model_and_optimizers(data, payload)
    sampled_starts, overlap = _sample_new_training_starts(data)
    history = []
    checkpoints = []
    saved_paths = []
    stopped_early = False
    started = time.perf_counter()

    model.train()
    probe.train()
    for local_step, offset in enumerate(
        range(0, len(sampled_starts), g21.BATCH_SIZE), start=1
    ):
        if local_step > ADDITIONAL_STEPS:
            break
        total_step = SOURCE_TOTAL_STEPS + local_step
        starts = sampled_starts[offset : offset + g21.BATCH_SIZE]
        x, y = g21.pack_batch(starts, data.text_ids)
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
            raise FloatingPointError(f"non-finite loss at total step {total_step}")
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
        if not torch.isfinite(core_grad).item() or not torch.isfinite(
            probe_grad
        ).item():
            raise FloatingPointError(f"non-finite gradient at step {total_step}")
        g21.clamp_binary_latents(model)

        if local_step == 1 or local_step % 10 == 0:
            history.append(
                {
                    "local_step": local_step,
                    "total_step": total_step,
                    "core_loss": float(core_loss.item()),
                    "probe_loss": float(probe_loss.item()),
                    "core_grad": float(core_grad),
                    "probe_grad": float(probe_grad),
                    "core_lr": LONG_LR,
                    "probe_lr": LONG_LR,
                }
            )
        if local_step == 1 or local_step % 100 == 0:
            elapsed = time.perf_counter() - started
            rate = local_step / max(elapsed, 1e-6)
            eta_minutes = (
                (ADDITIONAL_STEPS - local_step) / max(rate, 1e-6) / 60
            )
            print(
                f"[31-TRAIN] {total_step}/{TOTAL_STEPS} "
                f"core={core_loss.item():.4f} probe={probe_loss.item():.4f} "
                f"grad={float(core_grad):.3f} lr={LONG_LR:.2e} "
                f"ETA={eta_minutes:.1f}m"
            )

        if total_step in CHECKPOINT_TOTAL_STEPS:
            checkpoint = _measure(model, probe, data, total_step)
            checkpoints.append(checkpoint)
            path = _save_checkpoint(
                total_step,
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
                f"[31-CHECK/{total_step}] BPC={validation['glim_bpc']:.4f} "
                f"prefix={prefix:+.4f} order={order:+.4f} "
                f"repeat4={generation['repeat4']:.4f} "
                f"cycle={generation['cycle']:.4f}"
            )
            partial = {
                "code_version": CODE_VERSION,
                "status": "RUNNING" if total_step < TOTAL_STEPS else "MEASURED",
                "source_bpc": source_bpc,
                "source_prefix": source_prefix,
                "source_order": source_order,
                "checkpoints": checkpoints,
                "saved_checkpoints": saved_paths,
                "history": history,
            }
            _atomic_json_dump(partial, RESULTS_PATH)
            if total_step < TOTAL_STEPS and (
                generation["repeat4"] > CATASTROPHIC_REPEAT
                or generation["cycle"] > CATASTROPHIC_CYCLE
            ):
                print(f"[31-EARLY-STOP] catastrophic orbit at step {total_step}")
                stopped_early = True
                break
            model.train()
            probe.train()

    elapsed = time.perf_counter() - started
    final = checkpoints[-1]
    final_step = int(final["step"])
    final_bpc = float(final["validation"]["glim_bpc"])
    final_prefix = float(
        final["prefix_dependency"]["prefix_dependency_bpc"]
    )
    final_order = float(final["order_dependency"]["order_dependency_bpc"])
    generation = final["generation"]
    trajectory_safe = all(
        checkpoint["generation"]["repeat4"] <= CATASTROPHIC_REPEAT
        and checkpoint["generation"]["cycle"] <= CATASTROPHIC_CYCLE
        for checkpoint in checkpoints
    )
    gates = {
        "completed_5k": final_step == TOTAL_STEPS and not stopped_early,
        "bpc_gain": source_bpc - final_bpc >= BPC_GAIN_GATE,
        "prefix_retained": final_prefix >= source_prefix - PREFIX_DROP_GATE,
        "order_retained": final_order >= source_order - ORDER_DROP_GATE,
        "repeat4": generation["repeat4"] <= REPEAT4_GATE,
        "cycle": generation["cycle"] <= CYCLE_GATE,
        "cross6": generation["cross6"] <= CROSS6_GATE,
        "unique": generation["unique"] >= UNIQUE_GATE,
        "trajectory_safe": trajectory_safe,
        "no_training_start_reuse": overlap == 0,
    }
    if all(gates.values()):
        verdict = "SHORT_HORIZON_RELATION_5K_PASS"
        recommendation = "CONSIDER_20K"
        next_step = (
            "review the 5k trajectory and generation before authorizing a "
            "single 20k horizon run"
        )
    elif stopped_early:
        verdict = "SHORT_HORIZON_RELATION_5K_ORBIT_COLLAPSE"
        recommendation = "STOP_SCALING"
        next_step = "return to the last non-collapsed checkpoint"
    else:
        verdict = "SHORT_HORIZON_RELATION_5K_FAIL"
        recommendation = "STOP_SCALING"
        next_step = "close long scaling and analyze the failed registered gate"

    relation_xnor_ops = int(
        g21.N_CONTEXT_LAYERS
        * g21.BINARY_DIM
        * len(ACTIVE_HORIZONS)
        / len(g21.TIME_HORIZONS)
    )
    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Does the fixed 4/16-horizon XNOR relation preserve language, "
            "prefix/order dependence, and repetition safety through 5k steps?"
        ),
        "invariant": {
            "source": "GLIM3_30 step-2000 checkpoint",
            "source_total_steps": SOURCE_TOTAL_STEPS,
            "additional_steps": ADDITIONAL_STEPS,
            "total_steps": TOTAL_STEPS,
            "data": "same 50M corpus slice and vocabulary",
            "checkpoint_total_steps": list(CHECKPOINT_TOTAL_STEPS),
            "learning_rate": LONG_LR,
            "architecture_changes": 0,
            "new_parameters": 0,
            "new_state_bits_per_stream": 0,
            "training_start_overlap_with_30": overlap,
        },
        "source": {
            "bpc": source_bpc,
            "prefix_dependency_bpc": source_prefix,
            "order_dependency_bpc": source_order,
            "generation": source_generation,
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
        "long_horizon_recommendation": recommendation,
        "next": next_step,
        "claims": {
            "additional_backward_calls": final_step - SOURCE_TOTAL_STEPS,
            "packed_output_binary_executed": True,
            "packed_core_executed": 0,
            "packed_relation_xnor_executed": 0,
            "speed_superiority_claimed": False,
            "20k_success_claimed": False,
        },
    }
    _atomic_json_dump(result, RESULTS_PATH)

    print("\n" + "=" * 118)
    print("GLIM3 31 - SHORT-HORIZON RELATION 5K SCALING VERDICT")
    print("=" * 118)
    print(
        f"BPC {source_bpc:.4f}->{final_bpc:.4f} "
        f"gain={source_bpc - final_bpc:+.4f} total-step={final_step}"
    )
    print(
        f"prefix {source_prefix:+.4f}->{final_prefix:+.4f} | "
        f"order {source_order:+.4f}->{final_order:+.4f}"
    )
    print(
        f"repeat4={generation['repeat4']:.4f} "
        f"cycle={generation['cycle']:.4f} "
        f"cross6={generation['cross6']:.4f} "
        f"unique={generation['unique']:.4f}"
    )
    print(
        f"relation-XNOR eligible={relation_xnor_ops}/tok executed-packed=0 | "
        "new-state=0 new-parameters=0"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict}")
    print(f"[LONG] {recommendation}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    for path in saved_paths:
        print(f"[SAVE] {path}")
    return result


def main():
    print(f"[DEVICE] {g21.DEVICE} | AMP={g21.USE_AMP} dtype={g21.AMP_DTYPE}")
    print("[MODE] fixed GLIM3_30 short-horizon relation: total 2k -> 5k")
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    print(f"[PATH] checkpoint={SOURCE_CHECKPOINT_PATH}")
    print(
        f"[PLAN] additional={ADDITIONAL_STEPS} total={TOTAL_STEPS} "
        f"LR={LONG_LR:.1e} checks={CHECKPOINT_TOTAL_STEPS}"
    )
    data = g21.load_data()
    run(data)


if __name__ == "__main__":
    main()
