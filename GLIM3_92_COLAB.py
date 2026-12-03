#!/usr/bin/env python3
"""GLIM3_92: frame-addressed semantic register from the GLIM3_31 anchor.

Meaning hypothesis (Owner directive: find meaning):
  The 31 body lacks a place where distributional meaning can live.  The input
  identity is a pure function of the 58-bit frame, so "same glyph = same code"
  regardless of context, and no coordinate ever comes to encode "appears in
  similar contexts".  92 adds that coordinate as a *statistic*, not a gradient
  branch: for every frame we accumulate the sign of the context state that
  precedes its occurrences (an integer fingerprint counter), and the sign of
  that counter becomes the frame's binary distributional code.  A fixed
  minority of expansion channels in the input identity is re-purposed to carry
  this code.  This is the binary-native analogue of distributional embeddings
  (word2vec), and the input-side mirror of the GLIM5_08 output register.

Why this evades the three registered failures:
  - 61/62 (learned prototype message, causally harmful): 92 uses
    frame-addressed rows (named addresses, no nameless clustering) and no
    gradient-trained branch at all - the register is a no-grad statistic.
  - error-XOR reinjection (rejected: train/generate asymmetry): the register
    is filled during training and only *read* at generation; reading is
    identical in both modes, so no signal vanishes at generation time.
  - VSA (raw geometry): the fingerprint is formed by corpus statistics, so it
    is learned geometry in the v27 sense, not raw geometry.

Single variable on the GLIM3_31 anchor:
  control            = 31 checkpoint continued as-is for TRAIN_STEPS.
  semantic_register  = identical continuation + register blend/update.
  No new trainable parameters, no new recurrent state, no output change; the
  register is a V x dim integer-valued statistic buffer (float-simulated,
  integer-equivalent updates: +/-1 accumulation, truncated dyadic decay).

Float latent parameters, STE gradients, and float tensor simulation are
scaffolding.  Actual packed XNOR/popcount remains zero until a packed kernel
is implemented.
"""

import argparse
import gc
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_21_COLAB as g21
import GLIM3_22_COLAB as g22
import GLIM3_24_COLAB as g24
import GLIM3_30_COLAB as g30
import GLIM3_91_COLAB as g91


CODE_VERSION = "GLIM3_92"
RESULTS_PATH = os.environ.get(
    "GLIM3_92_RESULTS",
    "/content/drive/MyDrive/glim3_92_semantic_register_results.json",
)
CHECKPOINT_TEMPLATE = os.environ.get(
    "GLIM3_92_CHECKPOINT_TEMPLATE",
    "/content/drive/MyDrive/glim3_92_{arm}_step5500.pt",
)

SOURCE_TOTAL_STEPS = 5_000
TRAIN_STEPS = 500
MEASURE_STEPS = (0, 250, 500)
MID_EVAL_WINDOWS = 256
FINAL_EVAL_WINDOWS = 512

# Register geometry and dynamics.
SEM_CHANNELS = 128         # fixed identity tail channels carrying the code
SEM_CAP = 63.0             # integer counter cap (q7-equivalent)
SEM_DECAY_EVERY = 100      # steps between truncated dyadic decays
SEM_DECAY_SHIFT = 2        # C -= trunc(C / 2**shift)

# Gates identical to 91 where shared, plus register-health gates.
SEMANTIC_FINAL_GAIN_GATE = g91.SEMANTIC_FINAL_GAIN_GATE
SEMANTIC_DID_GATE = g91.SEMANTIC_DID_GATE
BPC_COST_GATE = g91.BPC_COST_GATE
PREFIX_DROP_GATE = g91.PREFIX_DROP_GATE
ORDER_DROP_GATE = g91.ORDER_DROP_GATE
REPEAT4_GATE = g91.REPEAT4_GATE
CYCLE_GATE = g91.CYCLE_GATE
CROSS6_GATE = g91.CROSS6_GATE
UNIQUE_GATE = g91.UNIQUE_GATE
CATASTROPHIC_REPEAT = g91.CATASTROPHIC_REPEAT
CATASTROPHIC_CYCLE = g91.CATASTROPHIC_CYCLE
REGISTER_FILL_GATE = 0.50        # fraction of semantic cells with nonzero code
REGISTER_SATURATION_GATE = 0.50  # fraction of semantic cells pinned at the cap
SEED = g21.SEED


class FrameSemanticRegister:
    """Per-frame integer fingerprint of preceding context-state signs."""

    def __init__(self, vocab_size, model):
        self.dim = int(model.dim)
        take = min(SEM_CHANNELS, self.dim // 2)
        mask = torch.zeros(self.dim, dtype=torch.bool)
        mask[self.dim - take :] = True
        self.mask = mask.to(g21.DEVICE)
        self.semantic_channels = int(mask.sum().item())
        # Float-simulated integer counters (values stay exact integers).
        self.counts = torch.zeros(
            vocab_size, self.dim, dtype=torch.float32, device=g21.DEVICE
        )
        self.update_calls = 0
        self.decay_calls = 0

    def blend(self, identity, token_ids):
        codes = torch.sign(self.counts[token_ids]).to(identity.dtype)
        usable = (codes != 0) & self.mask.view(
            *([1] * (identity.dim() - 1)), self.dim
        )
        return torch.where(usable, codes, identity)

    @torch.no_grad()
    def update(self, target_ids, states):
        signs = torch.sign(states.detach().float())
        flat_ids = target_ids.reshape(-1)
        flat_signs = signs.reshape(-1, self.dim)
        valid = flat_ids != 0
        if valid.any():
            self.counts.index_add_(
                0, flat_ids[valid], flat_signs[valid]
            )
            self.counts.clamp_(-SEM_CAP, SEM_CAP)
        self.update_calls += 1
        if self.update_calls % SEM_DECAY_EVERY == 0:
            self.counts -= torch.trunc(self.counts / float(2 ** SEM_DECAY_SHIFT))
            self.decay_calls += 1

    def health(self):
        cells = self.counts[1:, self.mask]
        nonzero = (cells != 0).float().mean().item()
        saturated = (cells.abs() >= SEM_CAP).float().mean().item()
        positive = (cells > 0).float().mean().item()
        integer_exact = bool(torch.equal(cells, torch.round(cells)))
        return {
            "semantic_channels": self.semantic_channels,
            "fill_rate": float(nonzero),
            "saturation_rate": float(saturated),
            "positive_rate": float(positive),
            "integer_exact": integer_exact,
            "update_calls": int(self.update_calls),
            "decay_calls": int(self.decay_calls),
            "buffer_bytes": int(self.counts.numel() * 1),  # int8-equivalent
        }


def _attach_register(model, register):
    base_encode = model.encode_ids

    def patched_encode(token_ids):
        return register.blend(base_encode(token_ids), token_ids)

    model.encode_ids = patched_encode
    return base_encode


def _build_arm(data, payload, arm):
    torch.manual_seed(SEED + 92001)
    model, probe = g30._build_model(data, payload)
    register = None
    if arm == "semantic_register":
        register = FrameSemanticRegister(len(data.char2idx), model)
    elif arm != "control":
        raise ValueError(f"unknown arm: {arm}")
    return model, probe, register


def _measure(model, probe, data, semantic_pairs, local_step, arm, register):
    windows = (
        FINAL_EVAL_WINDOWS if local_step == TRAIN_STEPS else MID_EVAL_WINDOWS
    )
    model.eval()
    probe.eval()
    validation = g21.evaluate(
        model, probe, data.val_starts, data.val_ids, windows, SEED + 92004
    )
    prefix = g22.prefix_dependency(model, data)
    order = g24.order_dependency(model, data)
    semantic = g91.semantic_continuation_metric(model, semantic_pairs)
    runs, generation = g21.packed_generation_set21(
        model, data, f"92-{arm}-{SOURCE_TOTAL_STEPS + local_step}"
    )
    return {
        "local_step": local_step,
        "total_step": SOURCE_TOTAL_STEPS + local_step,
        "validation": validation,
        "prefix_dependency": prefix,
        "order_dependency": order,
        "semantic_continuation": semantic,
        "register_health": register.health() if register else None,
        "generation": generation,
        "runs": runs,
    }


def _save_checkpoint(
    arm, model, probe, core_optimizer, probe_optimizer, scaler,
    data, measurements, history, register,
):
    path = CHECKPOINT_TEMPLATE.format(arm=arm)
    payload = {
        "code_version": CODE_VERSION,
        "architecture": "semantic_register",
        "arm": arm,
        "step": SOURCE_TOTAL_STEPS + TRAIN_STEPS,
        "model_state": model.state_dict(),
        "probe_state": probe.state_dict(),
        "core_optimizer_state": core_optimizer.state_dict(),
        "probe_optimizer_state": probe_optimizer.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "char2idx": data.char2idx,
        "checkpoints": measurements,
        "history": history,
        "register_counts": (
            register.counts.to(torch.int8).cpu() if register else None
        ),
    }
    torch.save(payload, path)
    return path


def _train_arm(arm, data, payload, sampled_starts, semantic_pairs):
    torch.manual_seed(SEED + 92010)
    model, probe, register = _build_arm(data, payload, arm)
    g21.verify_binary_invariants(model, len(data.char2idx))
    if register is not None:
        _attach_register(model, register)  # after invariants: cold C=0 keeps identity
    core_optimizer, probe_optimizer, scaler, optimizer_audit = (
        g91._make_optimizers(model, probe, data, payload)
    )
    measurements = [
        _measure(model, probe, data, semantic_pairs, 0, arm, register)
    ]
    history = []
    started = time.perf_counter()
    stopped_early = False

    model.train()
    probe.train()
    for step, offset in enumerate(
        range(0, len(sampled_starts), g21.BATCH_SIZE), start=1
    ):
        if step > TRAIN_STEPS:
            break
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
        if register is not None:
            register.update(y, states)

        if step == 1 or step % 10 == 0:
            history.append(
                {
                    "local_step": step,
                    "total_step": SOURCE_TOTAL_STEPS + step,
                    "core_loss": float(core_loss.item()),
                    "probe_loss": float(probe_loss.item()),
                    "core_grad": float(core_grad),
                    "probe_grad": float(probe_grad),
                    "learning_rate": g91.LEARNING_RATE,
                    "register_fill": (
                        register.health()["fill_rate"] if register else 0.0
                    ),
                }
            )
        if step == 1 or step % 100 == 0:
            elapsed = time.perf_counter() - started
            rate = step / max(elapsed, 1e-6)
            eta = (TRAIN_STEPS - step) / max(rate, 1e-6) / 60
            fill = register.health()["fill_rate"] if register else 0.0
            print(
                f"[92-TRAIN/{arm}] {step}/{TRAIN_STEPS} "
                f"core={core_loss.item():.4f} probe={probe_loss.item():.4f} "
                f"grad={float(core_grad):.3f} fill={fill:.3f} ETA={eta:.1f}m"
            )

        if step in MEASURE_STEPS[1:]:
            measurement = _measure(
                model, probe, data, semantic_pairs, step, arm, register
            )
            measurements.append(measurement)
            validation = measurement["validation"]
            semantic = measurement["semantic_continuation"]
            generation = measurement["generation"]
            health = measurement["register_health"] or {}
            print(
                f"[92-CHECK/{arm}/{step}] "
                f"BPC={validation['glim_bpc']:.4f} "
                f"semantic={semantic['margin_bpc']:+.4f} "
                f"repeat4={generation['repeat4']:.4f} "
                f"fill={health.get('fill_rate', 0.0):.3f} "
                f"sat={health.get('saturation_rate', 0.0):.3f}"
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
            if step < TRAIN_STEPS and (
                generation["repeat4"] > CATASTROPHIC_REPEAT
                or generation["cycle"] > CATASTROPHIC_CYCLE
            ):
                print(f"[92-EARLY-STOP/{arm}] catastrophic orbit at step {step}")
                stopped_early = True
                break
            model.train()
            probe.train()

    final = measurements[-1]
    checkpoint_path = None
    if int(final["local_step"]) == TRAIN_STEPS and not stopped_early:
        checkpoint_path = _save_checkpoint(
            arm, model, probe, core_optimizer, probe_optimizer, scaler,
            data, measurements, history, register,
        )
    result = {
        "arm": arm,
        "measurements": measurements,
        "history": history,
        "stopped_early": stopped_early,
        "elapsed_seconds": float(time.perf_counter() - started),
        "optimizer_audit": optimizer_audit,
        "checkpoint": checkpoint_path,
    }
    del model, probe, core_optimizer, probe_optimizer, scaler, register
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _classify(control, candidate, source):
    control_initial = control["measurements"][0]
    candidate_initial = candidate["measurements"][0]
    control_final = control["measurements"][-1]
    candidate_final = candidate["measurements"][-1]
    control_semantic_final = float(
        control_final["semantic_continuation"]["margin_bpc"]
    )
    candidate_semantic_final = float(
        candidate_final["semantic_continuation"]["margin_bpc"]
    )
    semantic_final_gain = candidate_semantic_final - control_semantic_final
    semantic_did = (
        candidate_semantic_final
        - float(candidate_initial["semantic_continuation"]["margin_bpc"])
        - (
            control_semantic_final
            - float(control_initial["semantic_continuation"]["margin_bpc"])
        )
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
    control_order = float(
        control_final["order_dependency"]["order_dependency_bpc"]
    )
    candidate_order = float(
        candidate_final["order_dependency"]["order_dependency_bpc"]
    )
    generation = candidate_final["generation"]
    health = candidate_final["register_health"] or {}
    completed = (
        int(control_final["local_step"]) == TRAIN_STEPS
        and int(candidate_final["local_step"]) == TRAIN_STEPS
        and not control["stopped_early"]
        and not candidate["stopped_early"]
    )
    gates = {
        "completed_pair": completed,
        "semantic_final_gain": semantic_final_gain >= SEMANTIC_FINAL_GAIN_GATE,
        "semantic_difference_in_differences": semantic_did >= SEMANTIC_DID_GATE,
        "bpc_non_regression": candidate_bpc <= control_bpc + BPC_COST_GATE,
        "source_bpc_non_regression": candidate_bpc <= source_bpc + BPC_COST_GATE,
        "prefix_retained": candidate_prefix >= control_prefix - PREFIX_DROP_GATE,
        "order_retained": candidate_order >= control_order - ORDER_DROP_GATE,
        "repeat4": generation["repeat4"] <= REPEAT4_GATE,
        "cycle": generation["cycle"] <= CYCLE_GATE,
        "cross6": generation["cross6"] <= CROSS6_GATE,
        "unique": generation["unique"] >= UNIQUE_GATE,
        "register_filled": health.get("fill_rate", 0.0) >= REGISTER_FILL_GATE,
        "register_not_saturated": (
            health.get("saturation_rate", 1.0) <= REGISTER_SATURATION_GATE
        ),
        "register_integer_exact": bool(health.get("integer_exact", False)),
    }
    if all(gates.values()):
        verdict = "SEMANTIC_REGISTER_PASS"
        next_step = (
            "meaning coordinate confirmed; run fresh-seed confirmation, then "
            "the 4/16 relation-removal ablation registered by Owner"
        )
    elif not completed:
        verdict = "SEMANTIC_REGISTER_RUNTIME_FAIL"
        next_step = "inspect the stopped paired trajectory; do not interpret formula"
    elif not gates["register_filled"]:
        verdict = "SEMANTIC_REGISTER_UNDERFILLED"
        next_step = (
            "fingerprints never formed; revisit decay cadence or channel budget "
            "before judging the meaning hypothesis"
        )
    elif (
        not gates["bpc_non_regression"]
        or not gates["source_bpc_non_regression"]
        or not gates["repeat4"]
    ):
        verdict = "SEMANTIC_REGISTER_TRADEOFF"
        next_step = "reject this register variant; preserve the GLIM3_31 anchor"
    else:
        verdict = "SEMANTIC_REGISTER_REJECT"
        next_step = "close the input-side statistic register formula"
    comparison = {
        "semantic_final_gain_bpc": semantic_final_gain,
        "semantic_difference_in_differences_bpc": semantic_did,
        "bpc_delta_candidate_minus_control": candidate_bpc - control_bpc,
        "bpc_delta_candidate_minus_source": candidate_bpc - source_bpc,
        "prefix_delta_candidate_minus_control": candidate_prefix - control_prefix,
        "order_delta_candidate_minus_control": candidate_order - control_order,
        "register_fill_rate": health.get("fill_rate", 0.0),
        "register_saturation_rate": health.get("saturation_rate", 0.0),
    }
    return verdict, next_step, gates, comparison


def run(data):
    payload, source_result, source_final = g91._load_source(data)
    sampled_starts, overlap = g91._sample_new_training_starts(data)
    semantic_pairs = g91._build_semantic_pairs(data)
    print(
        f"[SOURCE-92] BPC={source_final['validation']['glim_bpc']:.4f} "
        f"repeat4={source_final['generation']['repeat4']:.4f} "
        "strict-load=PASS vocab=PASS"
    )

    arms = {}
    for arm in ("control", "semantic_register"):
        print(f"\n[92-ARM] {arm}")
        arms[arm] = _train_arm(arm, data, payload, sampled_starts, semantic_pairs)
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
        arms["control"], arms["semantic_register"], source_final
    )
    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Does a frame-addressed statistic of preceding context-state signs, "
            "blended into fixed identity channels, create a usable binary "
            "meaning coordinate?"
        ),
        "invariant": {
            "source": "GLIM3_31 step-5000 checkpoint",
            "source_total_steps": SOURCE_TOTAL_STEPS,
            "additional_steps_per_arm": TRAIN_STEPS,
            "same_training_starts": True,
            "training_start_overlap_with_21_to_31": overlap,
            "learning_rate": g91.LEARNING_RATE,
            "new_trainable_parameters_per_arm": 0,
            "new_recurrent_state_bits_per_stream": 0,
            "output_change": 0,
            "statistic_buffer_int8_equiv_bytes": None,
        },
        "branch": {
            "name": "GLIM Frame-Addressed Semantic Register",
            "register_semantics": (
                "C[frame] += sign(previous context state) at each occurrence; "
                "code = sign(C); blend into fixed identity expansion channels"
            ),
            "semantic_channels_per_identity": None,
            "update_rule_gradient_free": True,
            "generation_time_register": "frozen read-only (read path identical)",
        },
        "source": source_final,
        "arms": arms,
        "comparison": comparison,
        "gates": gates,
        "verdict": verdict,
        "next": next_step,
        "claims": {
            "packed_output_binary_executed": True,
            "packed_register_executed": 0,
            "backward_calls_per_arm": TRAIN_STEPS,
            "register_updates_gradient_free": True,
            "speed_superiority_claimed": False,
            "rwkv_or_transformer_superiority_claimed": False,
            "no_bp_claimed": False,
        },
    }
    candidate_health = (
        arms["semantic_register"]["measurements"][-1]["register_health"] or {}
    )
    result["invariant"]["statistic_buffer_int8_equiv_bytes"] = candidate_health.get(
        "buffer_bytes"
    )
    result["branch"]["semantic_channels_per_identity"] = candidate_health.get(
        "semantic_channels"
    )
    g91._atomic_json_dump(result, RESULTS_PATH)

    control_final = arms["control"]["measurements"][-1]
    candidate_final = arms["semantic_register"]["measurements"][-1]
    print("\n" + "=" * 118)
    print("GLIM3 92 - FRAME-ADDRESSED SEMANTIC REGISTER VERDICT")
    print("=" * 118)
    print(
        f"BPC control={control_final['validation']['glim_bpc']:.4f} "
        f"register={candidate_final['validation']['glim_bpc']:.4f} "
        f"delta-control={comparison['bpc_delta_candidate_minus_control']:+.4f} "
        f"delta-source={comparison['bpc_delta_candidate_minus_source']:+.4f}"
    )
    print(
        f"semantic margin control="
        f"{control_final['semantic_continuation']['margin_bpc']:+.4f} "
        f"register="
        f"{candidate_final['semantic_continuation']['margin_bpc']:+.4f} "
        f"gain={comparison['semantic_final_gain_bpc']:+.4f} "
        f"DID={comparison['semantic_difference_in_differences_bpc']:+.4f}"
    )
    print(
        f"prefix delta={comparison['prefix_delta_candidate_minus_control']:+.4f} "
        f"order delta={comparison['order_delta_candidate_minus_control']:+.4f} "
        f"repeat4={candidate_final['generation']['repeat4']:.4f} "
        f"fill={comparison['register_fill_rate']:.3f} "
        f"sat={comparison['register_saturation_rate']:.3f}"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    for arm in arms.values():
        if arm["checkpoint"]:
            print(f"[SAVE] {arm['checkpoint']}")
    return result


class _MockBody:
    """Minimal stand-in with dim/bank_dim/encode_ids for the self-test."""

    def __init__(self, dim):
        self.dim = dim

    def encode_ids(self, token_ids):
        torch.manual_seed(92061)
        table = torch.sign(
            torch.randn(50, self.dim, device=g21.DEVICE)
        )
        table[table == 0] = 1.0
        return table[token_ids]


def _self_test():
    dim = 144
    body = _MockBody(dim)
    register = FrameSemanticRegister(50, body)
    if register.semantic_channels != min(SEM_CHANNELS, dim // 2):
        raise AssertionError("semantic channel budget mismatch")

    ids = torch.randint(1, 50, (2, 7), device=g21.DEVICE)
    identity = body.encode_ids(ids)

    # 1. Cold register: blend must be the exact identity (C=0 everywhere).
    blended = register.blend(identity, ids)
    if not torch.equal(blended, identity):
        raise AssertionError("cold register altered the identity")

    # 2. Update writes only integer counters, respects cap, skips UNK.
    states = torch.randn(2, 7, dim, device=g21.DEVICE)
    unk_ids = ids.clone()
    unk_ids[0, 0] = 0
    for _ in range(int(SEM_CAP) + 40):
        register.update(unk_ids, states)
    health = register.health()
    if not health["integer_exact"]:
        raise AssertionError("register counters left the integer lattice")
    if float(register.counts[0].abs().sum().item()) != 0.0:
        raise AssertionError("UNK row was written")
    if float(register.counts.abs().max().item()) > SEM_CAP:
        raise AssertionError("counter cap violated")

    # 3. Warm blend flips only masked channels toward codes; raw bits intact.
    blended = register.blend(identity, ids)
    raw_mask = ~register.mask
    if not torch.equal(
        blended[..., raw_mask], identity[..., raw_mask]
    ):
        raise AssertionError("raw slot channels were altered")
    warm = blended[..., register.mask]
    codes = torch.sign(register.counts[ids])[..., register.mask]
    replaced = codes != 0
    if not torch.equal(warm[replaced], codes[replaced].to(warm.dtype)):
        raise AssertionError("masked channels did not carry the code")

    # 4. Update stays outside autograd.
    tracked = torch.randn(2, 7, dim, device=g21.DEVICE, requires_grad=True)
    register.update(ids, tracked)
    if tracked.grad is not None:
        raise AssertionError("register update leaked gradients")

    # 5. Attach/patch path: blend applies through encode_ids wrapper.
    base = _attach_register(body, register)
    wrapped = body.encode_ids(ids)
    if not torch.equal(wrapped, register.blend(base(ids), ids)):
        raise AssertionError("attached encode path diverged from blend")

    print(
        f"[SELF-TEST] channels={register.semantic_channels}/{dim} "
        f"fill={health['fill_rate']:.3f} sat={health['saturation_rate']:.3f} "
        "integer=EXACT grad-free=PASS blend=PASS PASS"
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
    print("[MODE] paired 31-anchor control vs frame-addressed semantic register")
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    print(f"[PLAN] {TRAIN_STEPS} steps/arm LR={g91.LEARNING_RATE:.1e} measures={MEASURE_STEPS}")
    data = g21.load_data()
    run(data)


if __name__ == "__main__":
    main()
