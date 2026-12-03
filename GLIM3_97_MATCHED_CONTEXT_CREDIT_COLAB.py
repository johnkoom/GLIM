#!/usr/bin/env python3
"""GLIM3_97: paired matched-context semantic credit training.

Question:
  Can the unchanged GLIM3_31 binary body learn stronger semantic connection
  when training explicitly emphasizes ambiguous usage contexts that ordinary
  next-frame cross entropy underweights?

For many positions in a batch, another position is found with the same next
two GLIM frames but a different third frame. The candidate receives a local
margin loss between the true and foil third-frame logits. The control computes
the same pairs but gives the margin zero weight. Inference architecture,
parameters, recurrent state, and token operations are identical in both arms.
"""

import argparse
import gc
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_21_COLAB as g21
import GLIM3_22_COLAB as g22
import GLIM3_24_COLAB as g24
import GLIM3_30_COLAB as g30
import GLIM3_91_COLAB as g91
import GLIM3_92B_COLAB as g92b


CODE_VERSION = "GLIM3_97"
RESULTS_PATH = os.environ.get(
    "GLIM3_97_RESULTS",
    "/content/drive/MyDrive/glim3_97_matched_context_credit_results.json",
)
CHECKPOINT_TEMPLATE = os.environ.get(
    "GLIM3_97_CHECKPOINT_TEMPLATE",
    "/content/drive/MyDrive/glim3_97_{arm}_step5500.pt",
)

SOURCE_TOTAL_STEPS = 5_000
TRAIN_STEPS = 500
TOTAL_STEPS = SOURCE_TOTAL_STEPS + TRAIN_STEPS
MEASURE_STEPS = (0, 250, 500)
MID_EVAL_WINDOWS = 256
FINAL_EVAL_WINDOWS = 512
LEARNING_RATE = 1.0e-5

PAIR_POSITION_STRIDE = 4
MIN_PAIRS = 64
MAX_PAIRS = 8_192
CONTRASTIVE_MARGIN = 0.5
CONTRASTIVE_WEIGHT = 0.25

SEMANTIC_FINAL_GAIN_GATE = 0.010
SEMANTIC_DID_GATE = 0.005
BPC_COST_GATE = 0.010
SOURCE_BPC_COST_GATE = 0.010
PREFIX_DROP_GATE = 0.005
ORDER_DROP_GATE = 0.005
REPEAT4_GATE = 0.020
CYCLE_GATE = 0.150
CROSS6_GATE = 0.050
UNIQUE_GATE = 0.400
PAIR_ACTIVITY_GATE = 64
CATASTROPHIC_REPEAT = 0.30
CATASTROPHIC_CYCLE = 0.40
SEED = g21.SEED


def matched_context_credit(logits, targets):
    """Contrast true vs foil third frame after an identical two-frame prefix."""
    positions = torch.arange(
        0,
        targets.size(1) - 2,
        PAIR_POSITION_STRIDE,
        device=targets.device,
    )
    if positions.numel() == 0:
        return logits.sum() * 0.0, {
            "pairs": 0,
            "accuracy": 0.0,
            "margin": 0.0,
        }

    first = targets[:, positions]
    second = targets[:, positions + 1]
    third = targets[:, positions + 2]
    vocab = logits.size(-1)
    keys = (first.to(torch.int64) * vocab + second.to(torch.int64)).reshape(-1)
    thirds = third.reshape(-1)
    batch_ids = torch.arange(targets.size(0), device=targets.device).view(-1, 1)
    batch_ids = batch_ids.expand(-1, positions.numel()).reshape(-1)
    position_ids = positions.view(1, -1).expand(targets.size(0), -1).reshape(-1)

    order = torch.argsort(keys, stable=True)
    sorted_keys = keys[order]
    left = order[:-1]
    right = order[1:]
    valid = (
        (sorted_keys[:-1] == sorted_keys[1:])
        & (thirds[left] != thirds[right])
        & (batch_ids[left] != batch_ids[right])
        & (thirds[left] != 0)
        & (thirds[right] != 0)
    )
    left = left[valid]
    right = right[valid]
    if left.numel() > MAX_PAIRS:
        left = left[:MAX_PAIRS]
        right = right[:MAX_PAIRS]
    if left.numel() < MIN_PAIRS:
        zero = logits.sum() * 0.0
        return zero, {
            "pairs": int(left.numel()),
            "accuracy": 0.0,
            "margin": 0.0,
        }

    anchor_logits = logits[batch_ids[left], position_ids[left] + 2].float()
    true_logits = anchor_logits.gather(1, thirds[left, None]).squeeze(1)
    foil_logits = anchor_logits.gather(1, thirds[right, None]).squeeze(1)
    margins = true_logits - foil_logits
    loss = F.softplus(CONTRASTIVE_MARGIN - margins).mean()
    diagnostics = {
        "pairs": int(left.numel()),
        "accuracy": float((margins > 0).float().mean().detach().item()),
        "margin": float(margins.mean().detach().item()),
    }
    return loss, diagnostics


def _sample_training_starts(data):
    population = len(data.train_starts)
    used_count = SOURCE_TOTAL_STEPS * g21.BATCH_SIZE
    needed = TRAIN_STEPS * g21.BATCH_SIZE
    if used_count + needed > population:
        raise AssertionError("97 continuation exceeds unique training starts")
    rng_used = np.random.default_rng(SEED + 30002)
    used = rng_used.choice(
        population, size=2_000 * g21.BATCH_SIZE, replace=False, shuffle=True
    )
    available = np.ones(population, dtype=np.bool_)
    available[used] = False
    remaining = np.flatnonzero(available)
    rng_31 = np.random.default_rng(SEED + 31002)
    positions_31 = rng_31.choice(
        len(remaining), size=3_000 * g21.BATCH_SIZE, replace=False, shuffle=True
    )
    available[remaining[positions_31]] = False
    remaining = np.flatnonzero(available)
    rng = np.random.default_rng(SEED + 97002)
    selected = rng.choice(len(remaining), size=needed, replace=False, shuffle=True)
    return data.train_starts[remaining[selected]]


def _build(data, payload):
    torch.manual_seed(SEED + 97010)
    model, probe = g30._build_model(data, payload)
    core_optimizer, probe_optimizer, scaler = g30._make_optimizers(
        model, probe, payload
    )
    for optimizer in (core_optimizer, probe_optimizer):
        for group in optimizer.param_groups:
            group["lr"] = LEARNING_RATE
    return model, probe, core_optimizer, probe_optimizer, scaler


def _measure(model, probe, data, semantic_pairs, local_step, arm):
    windows = FINAL_EVAL_WINDOWS if local_step == TRAIN_STEPS else MID_EVAL_WINDOWS
    model.eval()
    probe.eval()
    validation = g21.evaluate(
        model,
        probe,
        data.val_starts,
        data.val_ids,
        windows,
        SEED + 97004,
    )
    prefix = g22.prefix_dependency(model, data)
    order = g24.order_dependency(model, data)
    semantic = g91.semantic_continuation_metric(model, semantic_pairs)
    runs, generation = g21.packed_generation_set21(
        model, data, f"97-{arm}-{SOURCE_TOTAL_STEPS + local_step}"
    )
    decode_grid = (
        g92b._decode_grid(model, probe, data, f"97-{arm}-{local_step}")
        if local_step == TRAIN_STEPS
        else None
    )
    return {
        "local_step": int(local_step),
        "total_step": int(SOURCE_TOTAL_STEPS + local_step),
        "validation": validation,
        "prefix_dependency": prefix,
        "order_dependency": order,
        "semantic_continuation": semantic,
        "generation": generation,
        "runs": runs,
        "decode_grid": decode_grid,
    }


def _save_checkpoint(
    arm,
    model,
    probe,
    core_optimizer,
    probe_optimizer,
    scaler,
    data,
    measurements,
    history,
):
    path = CHECKPOINT_TEMPLATE.format(arm=arm)
    torch.save(
        {
            "code_version": CODE_VERSION,
            "architecture": "short_horizon_xnor",
            "arm": arm,
            "step": TOTAL_STEPS,
            "model_state": model.state_dict(),
            "probe_state": probe.state_dict(),
            "core_optimizer_state": core_optimizer.state_dict(),
            "probe_optimizer_state": probe_optimizer.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "char2idx": data.char2idx,
            "measurements": measurements,
            "history": history,
            "inference_parameter_delta": 0,
            "inference_state_delta": 0,
            "inference_op_delta": 0,
        },
        path,
    )
    return path


def _train_arm(arm, data, payload, starts, semantic_pairs):
    model, probe, core_optimizer, probe_optimizer, scaler = _build(data, payload)
    g21.verify_binary_invariants(model, len(data.char2idx))
    measurements = [_measure(model, probe, data, semantic_pairs, 0, arm)]
    history = []
    pair_total = 0
    pair_batches = 0
    started = time.perf_counter()
    stopped_early = False

    model.train()
    probe.train()
    for step, offset in enumerate(range(0, len(starts), g21.BATCH_SIZE), start=1):
        if step > TRAIN_STEPS:
            break
        batch_starts = starts[offset : offset + g21.BATCH_SIZE]
        x, y = g21.pack_batch(batch_starts, data.text_ids)
        core_optimizer.zero_grad(set_to_none=True)
        probe_optimizer.zero_grad(set_to_none=True)
        with g21.autocast_ctx():
            logits, states = model(x, return_states=True)
            core_loss = g21.training_cross_entropy(logits, y)
            probe_states = states[:, g21.PROBE_STRIDE - 1 :: g21.PROBE_STRIDE]
            probe_targets = y[:, g21.PROBE_STRIDE - 1 :: g21.PROBE_STRIDE]
            probe_loss = g21.training_cross_entropy(
                probe(probe_states), probe_targets
            )
            credit_loss, credit = matched_context_credit(logits, y)
            weight = CONTRASTIVE_WEIGHT if arm == "matched_credit" else 0.0
            total_loss = core_loss + probe_loss + weight * credit_loss
        if not torch.isfinite(total_loss).item():
            raise FloatingPointError(f"{arm} non-finite loss at step {step}")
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
            raise FloatingPointError(f"{arm} non-finite gradient at step {step}")
        g21.clamp_binary_latents(model)
        pair_total += int(credit["pairs"])
        pair_batches += int(credit["pairs"] >= MIN_PAIRS)

        if step == 1 or step % 10 == 0:
            history.append(
                {
                    "local_step": step,
                    "core_loss": float(core_loss.item()),
                    "probe_loss": float(probe_loss.item()),
                    "credit_loss": float(credit_loss.item()),
                    "credit_weight": float(weight),
                    "credit_pairs": int(credit["pairs"]),
                    "credit_accuracy": float(credit["accuracy"]),
                    "credit_margin": float(credit["margin"]),
                    "core_grad": float(core_grad),
                    "probe_grad": float(probe_grad),
                }
            )
        if step == 1 or step % 100 == 0:
            elapsed = time.perf_counter() - started
            rate = step / max(elapsed, 1e-6)
            eta = (TRAIN_STEPS - step) / max(rate, 1e-6) / 60
            print(
                f"[97-TRAIN/{arm}] {step}/{TRAIN_STEPS} "
                f"core={core_loss.item():.4f} credit={credit_loss.item():.4f} "
                f"pairs={credit['pairs']} margin={credit['margin']:+.3f} "
                f"grad={float(core_grad):.3f} ETA={eta:.1f}m"
            )

        if step in MEASURE_STEPS[1:]:
            measurement = _measure(
                model, probe, data, semantic_pairs, step, arm
            )
            measurements.append(measurement)
            print(
                f"[97-CHECK/{arm}/{step}] "
                f"BPC={measurement['validation']['glim_bpc']:.4f} "
                f"semantic={measurement['semantic_continuation']['margin_bpc']:+.4f} "
                f"repeat4={measurement['generation']['repeat4']:.4f}"
            )
            g91._atomic_json_dump(
                {
                    "code_version": CODE_VERSION,
                    "status": "RUNNING",
                    "active_arm": arm,
                    "measurements": measurements,
                    "history": history,
                },
                RESULTS_PATH,
            )
            generation = measurement["generation"]
            if step < TRAIN_STEPS and (
                generation["repeat4"] > CATASTROPHIC_REPEAT
                or generation["cycle"] > CATASTROPHIC_CYCLE
            ):
                print(f"[97-EARLY-STOP/{arm}] catastrophic orbit at {step}")
                stopped_early = True
                break
            model.train()
            probe.train()

    final = measurements[-1]
    checkpoint = None
    if int(final["local_step"]) == TRAIN_STEPS and not stopped_early:
        checkpoint = _save_checkpoint(
            arm,
            model,
            probe,
            core_optimizer,
            probe_optimizer,
            scaler,
            data,
            measurements,
            history,
        )
    result = {
        "arm": arm,
        "measurements": measurements,
        "history": history,
        "pair_total": int(pair_total),
        "pair_batches": int(pair_batches),
        "mean_pairs_per_step": float(pair_total / max(len(history) and TRAIN_STEPS, 1)),
        "stopped_early": stopped_early,
        "elapsed_seconds": float(time.perf_counter() - started),
        "checkpoint": checkpoint,
    }
    del model, probe, core_optimizer, probe_optimizer, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _classify(control, candidate, source):
    control_initial = control["measurements"][0]
    candidate_initial = candidate["measurements"][0]
    control_final = control["measurements"][-1]
    candidate_final = candidate["measurements"][-1]
    control_sem_initial = float(
        control_initial["semantic_continuation"]["margin_bpc"]
    )
    candidate_sem_initial = float(
        candidate_initial["semantic_continuation"]["margin_bpc"]
    )
    control_sem = float(control_final["semantic_continuation"]["margin_bpc"])
    candidate_sem = float(candidate_final["semantic_continuation"]["margin_bpc"])
    semantic_gain = candidate_sem - control_sem
    semantic_did = (candidate_sem - candidate_sem_initial) - (
        control_sem - control_sem_initial
    )
    control_bpc = float(control_final["validation"]["glim_bpc"])
    candidate_bpc = float(candidate_final["validation"]["glim_bpc"])
    source_bpc = float(source["validation"]["glim_bpc"])
    control_prefix = float(
        control_final["prefix_dependency"]["prefix_dependency_bpc"]
    )
    candidate_prefix = float(
        candidate_final["prefix_dependency"]["prefix_dependency_bpc"]
    )
    control_order = float(control_final["order_dependency"]["order_dependency_bpc"])
    candidate_order = float(
        candidate_final["order_dependency"]["order_dependency_bpc"]
    )
    generation = candidate_final["generation"]
    completed = (
        int(control_final["local_step"]) == TRAIN_STEPS
        and int(candidate_final["local_step"]) == TRAIN_STEPS
        and not control["stopped_early"]
        and not candidate["stopped_early"]
    )
    comparison = {
        "semantic_final_gain_bpc": semantic_gain,
        "semantic_difference_in_differences_bpc": semantic_did,
        "bpc_delta_candidate_minus_control": candidate_bpc - control_bpc,
        "bpc_delta_candidate_minus_source": candidate_bpc - source_bpc,
        "prefix_delta_candidate_minus_control": candidate_prefix - control_prefix,
        "order_delta_candidate_minus_control": candidate_order - control_order,
        "candidate_mean_pairs_per_step": candidate["mean_pairs_per_step"],
    }
    gates = {
        "completed_pair": completed,
        "semantic_final_gain": semantic_gain >= SEMANTIC_FINAL_GAIN_GATE,
        "semantic_difference_in_differences": semantic_did >= SEMANTIC_DID_GATE,
        "bpc_vs_control": candidate_bpc <= control_bpc + BPC_COST_GATE,
        "bpc_vs_source": candidate_bpc <= source_bpc + SOURCE_BPC_COST_GATE,
        "prefix_retained": candidate_prefix >= control_prefix - PREFIX_DROP_GATE,
        "order_retained": candidate_order >= control_order - ORDER_DROP_GATE,
        "repeat4": generation["repeat4"] <= REPEAT4_GATE,
        "cycle": generation["cycle"] <= CYCLE_GATE,
        "cross6": generation["cross6"] <= CROSS6_GATE,
        "unique": generation["unique"] >= UNIQUE_GATE,
        "pair_activity": candidate["mean_pairs_per_step"] >= PAIR_ACTIVITY_GATE,
    }
    if all(gates.values()):
        verdict = "MATCHED_CONTEXT_CREDIT_PASS"
        next_step = "confirm semantic scaling without changing inference architecture"
    elif not completed:
        verdict = "MATCHED_CONTEXT_CREDIT_RUNTIME_FAIL"
        next_step = "inspect paired trajectory; do not interpret the formula"
    elif not gates["pair_activity"]:
        verdict = "MATCHED_CONTEXT_CREDIT_INVALID_LOW_ACTIVITY"
        next_step = "redesign pair mining; no semantic conclusion"
    elif not gates["semantic_final_gain"] or not gates["semantic_difference_in_differences"]:
        verdict = "MATCHED_CONTEXT_CREDIT_SEMANTIC_FAIL"
        next_step = "ordinary body lacks semantic assembly; move to an explicit binary assembly layer"
    else:
        verdict = "MATCHED_CONTEXT_CREDIT_TRADEOFF"
        next_step = "reject this training credit tradeoff; preserve GLIM3_31"
    return verdict, next_step, gates, comparison


def run(data):
    payload, source_result, source_final = g91._load_source(data)
    del source_result
    starts = _sample_training_starts(data)
    semantic_pairs = g91._build_semantic_pairs(data)
    arms = {}
    for arm in ("control", "matched_credit"):
        print(f"\n[97-ARM] {arm}")
        arms[arm] = _train_arm(arm, data, payload, starts, semantic_pairs)
        g91._atomic_json_dump(
            {
                "code_version": CODE_VERSION,
                "status": "ARM_COMPLETE",
                "source": source_final,
                "arms": arms,
            },
            RESULTS_PATH,
        )

    verdict, next_step, gates, comparison = _classify(
        arms["control"], arms["matched_credit"], source_final
    )
    result = {
        "code_version": CODE_VERSION,
        "objective": "semantic credit for ambiguous matched local contexts",
        "source": source_final,
        "train_steps_per_arm": TRAIN_STEPS,
        "contrastive_weight": CONTRASTIVE_WEIGHT,
        "contrastive_margin": CONTRASTIVE_MARGIN,
        "pair_position_stride": PAIR_POSITION_STRIDE,
        "arms": arms,
        "comparison": comparison,
        "gates": gates,
        "inference_parameter_delta": 0,
        "inference_state_delta": 0,
        "inference_op_delta": 0,
        "executed_packed_xnor": 0,
        "verdict": verdict,
        "next": next_step,
    }
    g91._atomic_json_dump(result, RESULTS_PATH)

    control = arms["control"]["measurements"][-1]
    candidate = arms["matched_credit"]["measurements"][-1]
    print("\n" + "=" * 118)
    print("GLIM3 97 - MATCHED CONTEXT SEMANTIC CREDIT VERDICT")
    print("=" * 118)
    print(
        f"BPC control={control['validation']['glim_bpc']:.4f} "
        f"candidate={candidate['validation']['glim_bpc']:.4f} "
        f"delta={comparison['bpc_delta_candidate_minus_control']:+.4f}"
    )
    print(
        f"semantic control={control['semantic_continuation']['margin_bpc']:+.4f} "
        f"candidate={candidate['semantic_continuation']['margin_bpc']:+.4f} "
        f"gain={comparison['semantic_final_gain_bpc']:+.4f} "
        f"DID={comparison['semantic_difference_in_differences_bpc']:+.4f}"
    )
    print(
        f"prefix delta={comparison['prefix_delta_candidate_minus_control']:+.4f} "
        f"order delta={comparison['order_delta_candidate_minus_control']:+.4f} "
        f"repeat4={candidate['generation']['repeat4']:.4f} "
        f"pairs/step={comparison['candidate_mean_pairs_per_step']:.1f}"
    )
    print("inference params=+0 state=+0 ops=+0 | executed packed-XNOR=0")
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    return result


def _self_test():
    torch.manual_seed(97001)
    batch, length, vocab = 96, 32, 101
    targets = torch.randint(1, vocab, (batch, length))
    targets[:, 0] = torch.arange(batch).remainder(8) + 1
    targets[:, 1] = torch.arange(batch).remainder(5) + 20
    targets[:, 2] = torch.arange(batch).remainder(7) + 40
    logits = torch.randn(batch, length, vocab, requires_grad=True)
    loss, diagnostics = matched_context_credit(logits, targets)
    loss.backward()
    if diagnostics["pairs"] < MIN_PAIRS:
        raise AssertionError("matched-context miner produced too few pairs")
    if logits.grad is None or not torch.isfinite(logits.grad).all():
        raise AssertionError("matched-context credit lost its gradient")
    print(
        f"[SELF-TEST] pairs={diagnostics['pairs']} "
        f"margin={diagnostics['margin']:+.3f} grad=PASS"
    )


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    arguments, unknown = parser.parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    return arguments


def main():
    arguments = _parse_args()
    if arguments.self_test:
        _self_test()
        return
    print(f"[DEVICE] {g21.DEVICE} | AMP={g21.USE_AMP} dtype={g21.AMP_DTYPE}")
    print("[MODE] paired unchanged inference body; matched-context credit only")
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    print(
        f"[PLAN] {TRAIN_STEPS} steps/arm LR={LEARNING_RATE:.1e} "
        f"weight={CONTRASTIVE_WEIGHT} margin={CONTRASTIVE_MARGIN}"
    )
    data = g21.load_data()
    run(data)


if __name__ == "__main__":
    main()
