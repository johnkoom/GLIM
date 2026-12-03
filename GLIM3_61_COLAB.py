#!/usr/bin/env python3
"""GLIM3_61: paired GLIM binary relation-prototype experiment from GLIM3_31.

The matched control and candidate add the same persistent binary prototype
bank to the proven GLIM3_31 short-horizon relation anchor.  The control
classifies the current GLIM word; the candidate classifies the bitwise XNOR
between the current and remembered GLIM words.  This isolates relational
meaning from added capacity, optimizer history, and output geometry.
"""

import argparse
import copy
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
import GLIM3_28_COLAB as g28
import GLIM3_30_COLAB as g30


CODE_VERSION = "GLIM3_61"
SOURCE_CHECKPOINT_PATH = os.environ.get(
    "GLIM3_61_SOURCE_CHECKPOINT",
    "/content/drive/MyDrive/glim3_31_short_relation_step5000.pt",
)
SOURCE_RESULTS_PATH = os.environ.get(
    "GLIM3_61_SOURCE_RESULTS",
    "/content/drive/MyDrive/glim3_31_short_relation_5k_results.json",
)
RESULTS_PATH = os.environ.get(
    "GLIM3_61_RESULTS",
    "/content/drive/MyDrive/glim3_61_relation_prototype_results.json",
)
CHECKPOINT_TEMPLATE = os.environ.get(
    "GLIM3_61_CHECKPOINT_TEMPLATE",
    "/content/drive/MyDrive/glim3_61_{arm}_step6000.pt",
)

SOURCE_TOTAL_STEPS = 5_000
TRAIN_STEPS = 1_000
TOTAL_STEPS = SOURCE_TOTAL_STEPS + TRAIN_STEPS
MEASURE_STEPS = (0, 250, 500, 1_000)
MID_EVAL_WINDOWS = 256
FINAL_EVAL_WINDOWS = 1_024
ACTIVE_HORIZONS = (4, 16)
LEARNING_RATE = 1.0e-5
RELATION_SCALE = g22.RELATION_SCALE
PROTOTYPES = 32
PROTOTYPE_FINAL_SCALE = RELATION_SCALE
PROTOTYPE_WARMUP_STEPS = 250

SEMANTIC_WINDOWS = 64
SEMANTIC_CONTEXT = 64
SEMANTIC_CONTINUATION = 16
SEMANTIC_MATCH = 2
SEMANTIC_POOL = 200_000
PROTOTYPE_DIAGNOSTIC_WINDOWS = 16

SEMANTIC_FINAL_GAIN_GATE = 0.015
SEMANTIC_DID_GATE = 0.010
BPC_COST_GATE = 0.010
PREFIX_DROP_GATE = 0.005
ORDER_DROP_GATE = 0.005
REPEAT4_GATE = 0.020
CYCLE_GATE = 0.150
CROSS6_GATE = 0.050
UNIQUE_GATE = 0.400
SIGN_FLIP_ACTIVITY_GATE = 0.001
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


class BinaryRelationPrototypeLayer(g28.MaskedXNORRelationLayer):
    """Classify form or transition bits with a shared learned binary basis."""

    def __init__(self, dim, source_mode, active_horizons=ACTIVE_HORIZONS):
        super().__init__(dim, active_horizons)
        if source_mode not in {"form", "relation"}:
            raise ValueError(f"unknown prototype source: {source_mode}")
        self.source_mode = source_mode
        self.active_horizons = tuple(active_horizons)
        self.prototype_weight = nn.Parameter(
            torch.empty(PROTOTYPES, self.horizon_dim)
        )
        self.prototype_mix = nn.Parameter(
            torch.empty(self.horizon_dim, PROTOTYPES)
        )
        nn.init.uniform_(self.prototype_weight, -0.25, 0.25)
        nn.init.uniform_(self.prototype_mix, -0.25, 0.25)
        self.prototype_scale = 0.0
        self.collect_prototype_diagnostics = False
        self._last_prototype_debug = None

    def _prototype_message(self, current, memory):
        message = torch.zeros_like(current)
        activations = []
        messages = []
        prototype_weight = g21.hard_sign(self.prototype_weight)
        prototype_mix = g21.hard_sign(self.prototype_mix)

        for index, horizon in enumerate(g21.TIME_HORIZONS):
            if horizon not in self.active_horizons:
                continue
            start = index * self.horizon_dim
            end = start + self.horizon_dim
            current_word = g21.hard_sign(current[..., start:end])
            remembered_word = g21.hard_sign(
                torch.roll(
                    memory[..., start:end],
                    shifts=g21.HORIZON_ROTATION_STEPS[index],
                    dims=-1,
                )
            )
            relation = current_word * remembered_word
            source = relation if self.source_mode == "relation" else current_word
            score = F.linear(source, prototype_weight)
            score = score / g21.power_of_two_divisor(self.horizon_dim)
            activation = g21.hard_sign(score)
            mixed = F.linear(activation, prototype_mix)
            mixed = g21.fixed_word(
                mixed / g21.power_of_two_divisor(PROTOTYPES)
            )
            message[..., start:end] = mixed
            activations.append(activation)
            messages.append(mixed)

        if self.collect_prototype_diagnostics:
            self._last_prototype_debug = {
                "activation": torch.cat(activations, dim=-1)
                .detach()
                .to(device="cpu", dtype=torch.int8),
                "message": torch.cat(messages, dim=-1)
                .detach()
                .to(device="cpu", dtype=torch.float32),
            }
        return message

    def _apply_context(self, current, memory):
        updated, read_gate = super()._apply_context(current, memory)
        if self.prototype_scale == 0.0 and not self.collect_prototype_diagnostics:
            return updated, read_gate
        message = self._prototype_message(current, memory)
        binary_read = (g21.hard_sign(read_gate - 0.5) + 1.0) * 0.5
        updated = g21.fixed_word(
            updated + self.prototype_scale * binary_read * message
        )
        return updated, read_gate


def _load_source(data):
    if not os.path.exists(SOURCE_CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"GLIM3_31 step-5000 checkpoint not found: {SOURCE_CHECKPOINT_PATH}"
        )
    if not os.path.exists(SOURCE_RESULTS_PATH):
        raise FileNotFoundError(f"GLIM3_31 result not found: {SOURCE_RESULTS_PATH}")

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
    if result.get("code_version") != "GLIM3_31":
        raise AssertionError("61 requires the registered GLIM3_31 result")
    if result.get("verdict") != "SHORT_HORIZON_RELATION_5K_FAIL":
        raise AssertionError("unexpected GLIM3_31 verdict")
    if result.get("long_horizon_recommendation") != "STOP_SCALING":
        raise AssertionError("61 requires the registered stop-scaling boundary")
    if payload.get("architecture") != "short_horizon_xnor":
        raise AssertionError("source architecture is not short_horizon_xnor")
    if int(payload.get("step", -1)) != SOURCE_TOTAL_STEPS:
        raise AssertionError("source checkpoint is not step 5000")
    if payload["char2idx"] != data.char2idx:
        raise AssertionError("checkpoint and corpus vocabularies differ")
    if not payload["checkpoints"] or int(payload["checkpoints"][-1]["step"]) != 5000:
        raise AssertionError("checkpoint metric history does not end at step 5000")
    final = result["checkpoints"][-1]
    if int(final["step"]) != 5000:
        raise AssertionError("result metric history does not end at step 5000")
    checkpoint_bpc = float(
        payload["checkpoints"][-1]["validation"]["glim_bpc"]
    )
    if abs(float(final["validation"]["glim_bpc"]) - checkpoint_bpc) > 1e-8:
        raise AssertionError("checkpoint and result BPC disagree")
    return payload, result, final


def _replace_with_relation_prototypes(model, source_mode):
    layers = []
    for base_layer in model.context_layers:
        layer = BinaryRelationPrototypeLayer(
            model.dim, source_mode, ACTIVE_HORIZONS
        ).to(g21.DEVICE)
        incompatible = layer.load_state_dict(
            base_layer.state_dict(), strict=False
        )
        expected_missing = {"prototype_weight", "prototype_mix"}
        if set(incompatible.missing_keys) != expected_missing:
            raise AssertionError(
                f"unexpected prototype missing keys: {incompatible.missing_keys}"
            )
        if incompatible.unexpected_keys:
            raise AssertionError(
                f"unexpected prototype state keys: {incompatible.unexpected_keys}"
            )
        layers.append(layer)
    model.context_layers = nn.ModuleList(layers)


def _build_arm(data, payload, arm):
    torch.manual_seed(SEED + 61001)
    model, probe = g30._build_model(data, payload)
    if arm == "control":
        source_mode = "form"
    elif arm == "relation_prototype":
        source_mode = "relation"
    else:
        raise ValueError(f"unknown arm: {arm}")
    _replace_with_relation_prototypes(model, source_mode)
    return model, probe


def _copy_optimizer_state_by_name(optimizer, model, source_model, source_state):
    source_names = [name for name, _ in source_model.named_parameters()]
    source_ids = []
    for group in source_state["param_groups"]:
        source_ids.extend(group["params"])
    if len(source_names) != len(source_ids):
        raise AssertionError("source optimizer and model parameter counts differ")
    source_by_name = dict(zip(source_names, source_ids))
    copied = 0
    for name, parameter in model.named_parameters():
        source_id = source_by_name.get(name)
        if source_id is None or source_id not in source_state["state"]:
            continue
        restored = {}
        for key, value in source_state["state"][source_id].items():
            restored[key] = (
                value.detach().clone().to(parameter.device)
                if torch.is_tensor(value)
                else copy.deepcopy(value)
            )
        optimizer.state[parameter] = restored
        copied += 1
    return copied, len(source_names)


def _set_prototype_scale(model, local_step):
    fraction = min(1.0, max(0.0, local_step / PROTOTYPE_WARMUP_STEPS))
    scale = PROTOTYPE_FINAL_SCALE * fraction
    for layer in model.context_layers:
        if not isinstance(layer, BinaryRelationPrototypeLayer):
            raise AssertionError("prototype scale applied to wrong layer type")
        layer.prototype_scale = float(scale)
    return float(scale)


def _make_optimizers(model, probe, data, payload):
    core_optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.01
    )
    probe_optimizer = torch.optim.AdamW(
        probe.parameters(), lr=LEARNING_RATE, weight_decay=0.01
    )
    source_model, _ = g30._build_model(data, payload)
    copied, source_parameters = _copy_optimizer_state_by_name(
        core_optimizer,
        model,
        source_model,
        payload["core_optimizer_state"],
    )
    del source_model
    if copied == 0:
        raise AssertionError("no source optimizer moments were restored")
    probe_optimizer.load_state_dict(payload["probe_optimizer_state"])
    for optimizer in (core_optimizer, probe_optimizer):
        for group in optimizer.param_groups:
            group["lr"] = LEARNING_RATE
    scaler = (
        torch.amp.GradScaler("cuda", enabled=g21.USE_SCALER)
        if g21.USE_SCALER
        else None
    )
    scaler_state = payload.get("scaler_state")
    if scaler is not None and scaler_state is not None:
        scaler.load_state_dict(scaler_state)
    return core_optimizer, probe_optimizer, scaler, {
        "restored_parameter_states": copied,
        "source_parameters": source_parameters,
        "new_parameter_tensors": sum(
            1
            for name, _ in model.named_parameters()
            if name.endswith("prototype_weight") or name.endswith("prototype_mix")
        ),
    }


def _sample_new_training_starts(data):
    population = len(data.train_starts)
    first_count = 2_000 * g21.BATCH_SIZE
    second_count = 3_000 * g21.BATCH_SIZE
    new_count = TRAIN_STEPS * g21.BATCH_SIZE
    if first_count + second_count + new_count > population:
        raise ValueError("paired continuation exceeds unique training-start pool")

    first_rng = np.random.default_rng(SEED + 30002)
    first = first_rng.choice(
        population, size=first_count, replace=False, shuffle=True
    )
    remaining_mask = np.ones(population, dtype=np.bool_)
    remaining_mask[first] = False
    remaining = np.flatnonzero(remaining_mask)
    second_rng = np.random.default_rng(SEED + 31002)
    second_positions = second_rng.choice(
        len(remaining), size=second_count, replace=False, shuffle=True
    )
    second = remaining[second_positions]
    remaining_mask[second] = False
    remaining = np.flatnonzero(remaining_mask)
    new_rng = np.random.default_rng(SEED + 61002)
    new_positions = new_rng.choice(
        len(remaining), size=new_count, replace=False, shuffle=True
    )
    selected = remaining[new_positions]
    overlap = int(
        np.intersect1d(np.concatenate((first, second)), selected).size
    )
    if overlap:
        raise AssertionError(f"61 reused {overlap} earlier training starts")
    return data.train_starts[selected], overlap


def _build_semantic_pairs(data):
    ids = data.val_ids
    needed = SEMANTIC_CONTEXT + SEMANTIC_CONTINUATION
    max_start = len(ids) - needed
    if max_start <= SEMANTIC_POOL:
        positions = np.arange(max_start, dtype=np.int64)
    else:
        rng = np.random.default_rng(SEED + 61003)
        positions = rng.choice(
            max_start, size=SEMANTIC_POOL, replace=False, shuffle=False
        )

    buckets = {}
    continuation_offset = SEMANTIC_CONTEXT
    for position in positions:
        key = tuple(
            int(value)
            for value in ids[
                position
                + continuation_offset : position
                + continuation_offset
                + SEMANTIC_MATCH
            ]
        )
        bucket = buckets.setdefault(key, [])
        if len(bucket) < 4:
            bucket.append(int(position))

    pairs = []
    for key in sorted(buckets):
        bucket = buckets[key]
        if len(bucket) < 2:
            continue
        true_start = bucket[0]
        true_continuation = ids[
            true_start
            + SEMANTIC_CONTEXT : true_start
            + SEMANTIC_CONTEXT
            + SEMANTIC_CONTINUATION
        ]
        foil_start = None
        for candidate in bucket[1:]:
            foil_continuation = ids[
                candidate
                + SEMANTIC_CONTEXT : candidate
                + SEMANTIC_CONTEXT
                + SEMANTIC_CONTINUATION
            ]
            if not np.array_equal(
                true_continuation[SEMANTIC_MATCH:],
                foil_continuation[SEMANTIC_MATCH:],
            ):
                foil_start = candidate
                break
        if foil_start is None:
            continue
        context = ids[true_start : true_start + SEMANTIC_CONTEXT].copy()
        foil_continuation = ids[
            foil_start
            + SEMANTIC_CONTEXT : foil_start
            + SEMANTIC_CONTEXT
            + SEMANTIC_CONTINUATION
        ].copy()
        if not np.array_equal(
            true_continuation[:SEMANTIC_MATCH],
            foil_continuation[:SEMANTIC_MATCH],
        ):
            raise AssertionError("semantic foil lost its matched local prefix")
        pairs.append(
            (context, true_continuation.copy(), foil_continuation)
        )
        if len(pairs) == SEMANTIC_WINDOWS:
            break
    if len(pairs) != SEMANTIC_WINDOWS:
        raise RuntimeError(
            f"only built {len(pairs)} of {SEMANTIC_WINDOWS} semantic pairs"
        )

    contexts = np.stack([pair[0] for pair in pairs])
    true_continuations = np.stack([pair[1] for pair in pairs])
    foil_continuations = np.stack([pair[2] for pair in pairs])
    true_inputs = np.concatenate(
        (contexts, true_continuations[:, :-1]), axis=1
    )
    foil_inputs = np.concatenate(
        (contexts, foil_continuations[:, :-1]), axis=1
    )
    return {
        "true_inputs": true_inputs,
        "true_targets": true_continuations,
        "foil_inputs": foil_inputs,
        "foil_targets": foil_continuations,
    }


def _continuation_bpc(model, inputs, targets):
    x = torch.as_tensor(inputs, device=g21.DEVICE, dtype=torch.long)
    y = torch.as_tensor(targets, device=g21.DEVICE, dtype=torch.long)
    score_start = SEMANTIC_CONTEXT - 1 + SEMANTIC_MATCH
    score_end = SEMANTIC_CONTEXT - 1 + SEMANTIC_CONTINUATION
    with torch.inference_mode():
        with g21.autocast_ctx():
            logits = model(x)
        token_losses = F.cross_entropy(
            logits[:, score_start:score_end].float().reshape(
                -1, logits.size(-1)
            ),
            y[:, SEMANTIC_MATCH:].reshape(-1),
            reduction="none",
        ).reshape(y.size(0), -1)
    return token_losses.mean(dim=1) / math.log(2)


def semantic_continuation_metric(model, pairs):
    model.eval()
    true_bpc = _continuation_bpc(
        model, pairs["true_inputs"], pairs["true_targets"]
    )
    foil_bpc = _continuation_bpc(
        model, pairs["foil_inputs"], pairs["foil_targets"]
    )
    margin = foil_bpc - true_bpc
    return {
        "windows": SEMANTIC_WINDOWS,
        "context_tokens": SEMANTIC_CONTEXT,
        "matched_continuation_tokens": SEMANTIC_MATCH,
        "scored_tokens": SEMANTIC_CONTINUATION - SEMANTIC_MATCH,
        "true_bpc": float(true_bpc.mean().item()),
        "foil_bpc": float(foil_bpc.mean().item()),
        "margin_bpc": float(margin.mean().item()),
        "true_preferred_rate": float((margin > 0).float().mean().item()),
    }


def _selected_prototype_signs(model):
    prototypes = []
    mixers = []
    for layer in model.context_layers:
        if not isinstance(layer, BinaryRelationPrototypeLayer):
            raise AssertionError("prototype sign audit found wrong layer")
        prototypes.append(g21.hard_sign(layer.prototype_weight).detach().cpu())
        mixers.append(g21.hard_sign(layer.prototype_mix).detach().cpu())
    return {
        "prototype": torch.cat([item.reshape(-1) for item in prototypes]),
        "mixer": torch.cat([item.reshape(-1) for item in mixers]),
    }


def _prototype_sign_flip(source_signs, model):
    current = _selected_prototype_signs(model)
    prototype = float(
        (source_signs["prototype"] != current["prototype"]).float().mean()
    )
    mixer = float((source_signs["mixer"] != current["mixer"]).float().mean())
    return {
        "prototype": prototype,
        "mixer": mixer,
        "combined": 0.5 * (prototype + mixer),
        "selected_signs": int(
            source_signs["prototype"].numel() + source_signs["mixer"].numel()
        ),
    }


def prototype_diagnostics(model, data):
    if not all(
        isinstance(layer, BinaryRelationPrototypeLayer)
        for layer in model.context_layers
    ):
        return None
    starts = data.val_starts[:PROTOTYPE_DIAGNOSTIC_WINDOWS]
    x, _ = g21.pack_batch(starts, data.val_ids)
    for layer in model.context_layers:
        layer.collect_prototype_diagnostics = True
    model.eval()
    with torch.inference_mode():
        with g21.autocast_ctx():
            model(x)

    layer_results = []
    for layer in model.context_layers:
        debug = layer._last_prototype_debug
        layer.collect_prototype_diagnostics = False
        layer._last_prototype_debug = None
        if debug is None:
            raise AssertionError("prototype layer did not emit diagnostics")
        activation = debug["activation"]
        message = debug["message"]
        flat = (activation.reshape(-1, activation.size(-1)).numpy() > 0)
        packed = np.packbits(flat, axis=1)
        unique = np.unique(packed, axis=0).shape[0] / max(len(packed), 1)
        if activation.ndim == 3 and activation.size(1) > 1:
            change = float(
                (activation[:, 1:] != activation[:, :-1]).float().mean().item()
            )
        else:
            change = 0.0
        saturation_level = ((1 << (g21.WORD_BITS - 1)) - 1) / (
            1 << g21.WORD_FRAC_BITS
        )
        layer_results.append(
            {
                "activation_positive": float(
                    (activation > 0).float().mean().item()
                ),
                "activation_adjacent_change": change,
                "activation_signature_unique": float(unique),
                "message_abs_mean": float(message.abs().mean().item()),
                "message_nonzero": float((message != 0).float().mean().item()),
                "message_saturation": float(
                    (message.abs() >= saturation_level).float().mean().item()
                ),
            }
        )
    aggregate = {
        key: float(np.mean([layer[key] for layer in layer_results]))
        for key in layer_results[0]
    }
    return {"layers": layer_results, "mean": aggregate}


def _measure(model, probe, data, semantic_pairs, local_step, source_signs, arm):
    prototype_scale = _set_prototype_scale(model, local_step)
    windows = FINAL_EVAL_WINDOWS if local_step == TRAIN_STEPS else MID_EVAL_WINDOWS
    model.eval()
    probe.eval()
    validation = g21.evaluate(
        model,
        probe,
        data.val_starts,
        data.val_ids,
        windows,
        SEED + 61004,
    )
    prefix = g22.prefix_dependency(model, data)
    order = g24.order_dependency(model, data)
    semantic = semantic_continuation_metric(model, semantic_pairs)
    runs, generation = g21.packed_generation_set21(
        model, data, f"61-{arm}-{SOURCE_TOTAL_STEPS + local_step}"
    )
    return {
        "local_step": local_step,
        "total_step": SOURCE_TOTAL_STEPS + local_step,
        "validation": validation,
        "prefix_dependency": prefix,
        "order_dependency": order,
        "semantic_continuation": semantic,
        "prototype_scale": prototype_scale,
        "prototype_sign_flip": _prototype_sign_flip(source_signs, model),
        "prototype_diagnostics": prototype_diagnostics(model, data),
        "generation": generation,
        "runs": runs,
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
    payload = {
        "code_version": CODE_VERSION,
        "architecture": f"short_horizon_xnor_plus_{arm}",
        "arm": arm,
        "model_state": model.state_dict(),
        "probe_state": probe.state_dict(),
        "core_optimizer_state": core_optimizer.state_dict(),
        "probe_optimizer_state": probe_optimizer.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "char2idx": data.char2idx,
        "step": TOTAL_STEPS,
        "measurements": measurements,
        "history": history,
    }
    torch.save(payload, path)
    return path


def _train_arm(arm, data, payload, sampled_starts, semantic_pairs):
    torch.manual_seed(SEED + 61010)
    model, probe = _build_arm(data, payload, arm)
    source_signs = _selected_prototype_signs(model)
    g21.verify_binary_invariants(model, len(data.char2idx))
    core_optimizer, probe_optimizer, scaler, optimizer_audit = _make_optimizers(
        model, probe, data, payload
    )
    measurements = [
        _measure(model, probe, data, semantic_pairs, 0, source_signs, arm)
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
        prototype_scale = _set_prototype_scale(model, step)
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

        if step == 1 or step % 10 == 0:
            history.append(
                {
                    "local_step": step,
                    "total_step": SOURCE_TOTAL_STEPS + step,
                    "core_loss": float(core_loss.item()),
                    "probe_loss": float(probe_loss.item()),
                    "core_grad": float(core_grad),
                    "probe_grad": float(probe_grad),
                    "learning_rate": LEARNING_RATE,
                    "prototype_scale": prototype_scale,
                }
            )
        if step == 1 or step % 100 == 0:
            elapsed = time.perf_counter() - started
            rate = step / max(elapsed, 1e-6)
            eta = (TRAIN_STEPS - step) / max(rate, 1e-6) / 60
            print(
                f"[61-TRAIN/{arm}] {step}/{TRAIN_STEPS} "
                f"core={core_loss.item():.4f} probe={probe_loss.item():.4f} "
                f"grad={float(core_grad):.3f} scale={prototype_scale:.3f} "
                f"ETA={eta:.1f}m"
            )

        if step in MEASURE_STEPS[1:]:
            measurement = _measure(
                model,
                probe,
                data,
                semantic_pairs,
                step,
                source_signs,
                arm,
            )
            measurements.append(measurement)
            validation = measurement["validation"]
            semantic = measurement["semantic_continuation"]
            generation = measurement["generation"]
            sign_flip = measurement["prototype_sign_flip"]["combined"]
            print(
                f"[61-CHECK/{arm}/{step}] "
                f"BPC={validation['glim_bpc']:.4f} "
                f"semantic={semantic['margin_bpc']:+.4f} "
                f"repeat4={generation['repeat4']:.4f} "
                f"sign-flip={sign_flip:.5f}"
            )
            _atomic_json_dump(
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
                print(f"[61-EARLY-STOP/{arm}] catastrophic orbit at step {step}")
                stopped_early = True
                break
            model.train()
            probe.train()

    final = measurements[-1]
    checkpoint_path = None
    if int(final["local_step"]) == TRAIN_STEPS and not stopped_early:
        checkpoint_path = _save_checkpoint(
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
        "stopped_early": stopped_early,
        "elapsed_seconds": float(time.perf_counter() - started),
        "optimizer_audit": optimizer_audit,
        "checkpoint": checkpoint_path,
    }
    del model, probe, core_optimizer, probe_optimizer, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _classify(control, candidate):
    control_initial = control["measurements"][0]
    candidate_initial = candidate["measurements"][0]
    control_final = control["measurements"][-1]
    candidate_final = candidate["measurements"][-1]
    control_semantic_initial = float(
        control_initial["semantic_continuation"]["margin_bpc"]
    )
    candidate_semantic_initial = float(
        candidate_initial["semantic_continuation"]["margin_bpc"]
    )
    control_semantic_final = float(
        control_final["semantic_continuation"]["margin_bpc"]
    )
    candidate_semantic_final = float(
        candidate_final["semantic_continuation"]["margin_bpc"]
    )
    semantic_final_gain = candidate_semantic_final - control_semantic_final
    semantic_did = (
        candidate_semantic_final
        - candidate_semantic_initial
        - (control_semantic_final - control_semantic_initial)
    )
    control_bpc = float(control_final["validation"]["glim_bpc"])
    candidate_bpc = float(candidate_final["validation"]["glim_bpc"])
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
    sign_flip = float(candidate_final["prototype_sign_flip"]["combined"])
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
        "prefix_retained": candidate_prefix >= control_prefix - PREFIX_DROP_GATE,
        "order_retained": candidate_order >= control_order - ORDER_DROP_GATE,
        "repeat4": generation["repeat4"] <= REPEAT4_GATE,
        "cycle": generation["cycle"] <= CYCLE_GATE,
        "cross6": generation["cross6"] <= CROSS6_GATE,
        "unique": generation["unique"] >= UNIQUE_GATE,
        "prototype_sign_activity": sign_flip >= SIGN_FLIP_ACTIVITY_GATE,
    }
    if all(gates.values()):
        verdict = "BINARY_RELATION_PROTOTYPE_PASS"
        next_step = "retain relation prototypes and authorize a longer language run"
    elif not completed:
        verdict = "BINARY_RELATION_PROTOTYPE_RUNTIME_FAIL"
        next_step = "inspect the stopped paired trajectory; do not interpret formula"
    elif (
        not gates["semantic_final_gain"]
        or not gates["semantic_difference_in_differences"]
    ) and not gates["prototype_sign_activity"]:
        verdict = "BINARY_PROTOTYPE_OPTIMIZATION_STALLED"
        next_step = "change binary credit delivery before rejecting prototype algebra"
    elif not gates["bpc_non_regression"] or not gates["repeat4"]:
        verdict = "BINARY_RELATION_PROTOTYPE_TRADEOFF"
        next_step = "reject this prototype formula; preserve the GLIM3_31 anchor"
    else:
        verdict = "BINARY_RELATION_PROTOTYPE_FORMULA_REJECT"
        next_step = "close this relation-prototype formula"
    comparison = {
        "semantic_final_gain_bpc": semantic_final_gain,
        "semantic_difference_in_differences_bpc": semantic_did,
        "bpc_delta_candidate_minus_control": candidate_bpc - control_bpc,
        "prefix_delta_candidate_minus_control": candidate_prefix - control_prefix,
        "order_delta_candidate_minus_control": candidate_order - control_order,
        "candidate_prototype_sign_flip": sign_flip,
    }
    return verdict, next_step, gates, comparison


def run(data):
    payload, source_result, source_final = _load_source(data)
    sampled_starts, overlap = _sample_new_training_starts(data)
    semantic_pairs = _build_semantic_pairs(data)
    print(
        f"[SOURCE-61] {SOURCE_CHECKPOINT_PATH} "
        f"BPC={source_final['validation']['glim_bpc']:.4f} "
        f"repeat4={source_final['generation']['repeat4']:.4f} "
        "strict-load=PASS vocab=PASS"
    )
    print(
        f"[SEMANTIC-PAIR] windows={SEMANTIC_WINDOWS} "
        f"context={SEMANTIC_CONTEXT} match={SEMANTIC_MATCH} "
        f"score={SEMANTIC_CONTINUATION - SEMANTIC_MATCH}"
    )

    arms = {}
    for arm in ("control", "relation_prototype"):
        print(f"\n[61-ARM] {arm}")
        arms[arm] = _train_arm(
            arm, data, payload, sampled_starts, semantic_pairs
        )
        _atomic_json_dump(
            {
                "code_version": CODE_VERSION,
                "status": "ARM_COMPLETE",
                "source": source_final,
                "arms": arms,
            },
            RESULTS_PATH,
        )

    verdict, next_step, gates, comparison = _classify(
        arms["control"], arms["relation_prototype"]
    )
    direct_relation_ops = int(
        g21.N_CONTEXT_LAYERS
        * len(ACTIVE_HORIZONS)
        * (g21.BINARY_DIM // len(g21.TIME_HORIZONS))
    )
    prototype_ops = int(
        g21.N_CONTEXT_LAYERS
        * len(ACTIVE_HORIZONS)
        * 2
        * PROTOTYPES
        * (g21.BINARY_DIM // len(g21.TIME_HORIZONS))
    )
    prototype_parameters = int(
        g21.N_CONTEXT_LAYERS
        * 2
        * PROTOTYPES
        * (g21.BINARY_DIM // len(g21.TIME_HORIZONS))
    )
    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Do persistent learned binary prototypes over current-memory XNOR "
            "relations improve continuation meaning over matched form prototypes?"
        ),
        "invariant": {
            "source": "GLIM3_31 step-5000 checkpoint",
            "source_total_steps": SOURCE_TOTAL_STEPS,
            "additional_steps_per_arm": TRAIN_STEPS,
            "same_training_starts": True,
            "training_start_overlap_with_21_to_31": overlap,
            "same_source_optimizer_moments": True,
            "same_new_parameter_initialization": True,
            "learning_rate": LEARNING_RATE,
            "active_horizons": list(ACTIVE_HORIZONS),
            "output_change": 0,
            "decay_change": 0,
            "rotor_change": 0,
            "new_parameters_per_arm": prototype_parameters,
            "new_state_bits_per_stream": 0,
            "prototype_warmup_steps": PROTOTYPE_WARMUP_STEPS,
            "prototype_final_scale": PROTOTYPE_FINAL_SCALE,
        },
        "branch": {
            "name": "GLIM Binary Relation Prototype Basis",
            "prototype_count": PROTOTYPES,
            "prototype_bits": g21.BINARY_DIM // len(g21.TIME_HORIZONS),
            "control_source": "current GLIM horizon word",
            "candidate_source": "XNOR(current, remembered GLIM horizon word)",
            "shared_across_active_horizons_within_layer": True,
            "anchor_relation_xnor_eligible_ops_per_token": direct_relation_ops,
            "additional_prototype_xnor_eligible_ops_per_token": prototype_ops,
            "actual_packed_prototype_xnor": 0,
            "actual_packed_relation_xnor": 0,
        },
        "source": source_final,
        "arms": arms,
        "comparison": comparison,
        "gates": gates,
        "verdict": verdict,
        "next": next_step,
        "claims": {
            "packed_output_binary_executed": True,
            "packed_core_executed": 0,
            "packed_prototype_xnor_executed": 0,
            "backward_calls_per_arm": TRAIN_STEPS,
            "speed_superiority_claimed": False,
            "rwkv_or_transformer_superiority_claimed": False,
            "no_bp_claimed": False,
        },
    }
    _atomic_json_dump(result, RESULTS_PATH)

    control_final = arms["control"]["measurements"][-1]
    candidate_final = arms["relation_prototype"]["measurements"][-1]
    print("\n" + "=" * 118)
    print("GLIM3 61 - BINARY RELATION-PROTOTYPE PAIRED VERDICT")
    print("=" * 118)
    print(
        f"BPC control={control_final['validation']['glim_bpc']:.4f} "
        f"relation-prototype={candidate_final['validation']['glim_bpc']:.4f} "
        f"delta={comparison['bpc_delta_candidate_minus_control']:+.4f}"
    )
    print(
        f"semantic margin control="
        f"{control_final['semantic_continuation']['margin_bpc']:+.4f} "
        f"relation-prototype="
        f"{candidate_final['semantic_continuation']['margin_bpc']:+.4f} "
        f"gain={comparison['semantic_final_gain_bpc']:+.4f} "
        f"DID={comparison['semantic_difference_in_differences_bpc']:+.4f}"
    )
    print(
        f"prefix delta={comparison['prefix_delta_candidate_minus_control']:+.4f} "
        f"order delta={comparison['order_delta_candidate_minus_control']:+.4f} "
        f"repeat4={candidate_final['generation']['repeat4']:.4f} "
        f"cycle={candidate_final['generation']['cycle']:.4f}"
    )
    print(
        f"prototype sign-flip="
        f"{comparison['candidate_prototype_sign_flip']:.5f} | "
        f"prototype-XNOR eligible={prototype_ops:,}/tok executed-packed=0"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    for arm in arms.values():
        if arm["checkpoint"]:
            print(f"[SAVE] {arm['checkpoint']}")
    return result


def _self_test():
    torch.manual_seed(61061)
    dim = 64
    base = g28.MaskedXNORRelationLayer(dim, ACTIVE_HORIZONS)
    torch.manual_seed(61062)
    control = BinaryRelationPrototypeLayer(dim, "form", ACTIVE_HORIZONS)
    control.load_state_dict(base.state_dict(), strict=False)
    torch.manual_seed(61062)
    candidate = BinaryRelationPrototypeLayer(dim, "relation", ACTIVE_HORIZONS)
    candidate.load_state_dict(base.state_dict(), strict=False)
    if sum(parameter.numel() for parameter in control.parameters()) != sum(
        parameter.numel() for parameter in candidate.parameters()
    ):
        raise AssertionError("paired prototype parameter counts differ")
    for key, value in control.state_dict().items():
        if not torch.equal(value, candidate.state_dict()[key]):
            raise AssertionError(f"paired initialization differs at {key}")

    current = g21.fixed_word(torch.randn(2, 7, dim))
    memory = g21.fixed_word(torch.randn(2, 7, dim))
    base.eval()
    control.eval()
    candidate.eval()
    with torch.inference_mode():
        base_full = base(current)
        control_full = control(current)
        candidate_full = candidate(current)
    if not torch.equal(base_full, control_full) or not torch.equal(
        base_full, candidate_full
    ):
        raise AssertionError("zero-scale checkpoint boundary is not exact")

    control.prototype_scale = PROTOTYPE_FINAL_SCALE
    candidate.prototype_scale = PROTOTYPE_FINAL_SCALE
    with torch.inference_mode():
        control_message = control._prototype_message(current, memory)
        candidate_message = candidate._prototype_message(current, memory)
    if torch.equal(control_message, candidate_message):
        raise AssertionError("form and relation prototype messages did not separate")

    with torch.inference_mode():
        full = candidate(current)
        cache = None
        steps = []
        for position in range(current.size(1)):
            state, cache, _ = candidate.step(
                current[:, position], cache=cache
            )
            steps.append(state)
        stepped = torch.stack(steps, dim=1)
    error = float((full - stepped).abs().max().item())
    if error > 1e-5:
        raise AssertionError(f"prototype full/step mismatch: {error:.3e}")

    train_current = g21.fixed_word(torch.randn(2, 3, dim, requires_grad=True))
    train_memory = g21.fixed_word(torch.randn(2, 3, dim))
    candidate.zero_grad(set_to_none=True)
    candidate._prototype_message(train_current, train_memory).mean().backward()
    if candidate.prototype_weight.grad is None or candidate.prototype_mix.grad is None:
        raise AssertionError("prototype formula did not deliver binary gradients")

    added_params = 6 * 2 * PROTOTYPES * 128
    prototype_ops = 6 * 2 * 2 * PROTOTYPES * 128
    if added_params != 49_152 or prototype_ops != 98_304:
        raise AssertionError("registered operation counts changed")
    print(
        f"[SELF-TEST] added-params={added_params} state=0 "
        f"full-step={error:.2e} prototype-XNOR={prototype_ops} PASS"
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
    print("[MODE] paired 31-anchor form vs binary relation prototypes")
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    print(f"[PATH] checkpoint={SOURCE_CHECKPOINT_PATH}")
    print(
        f"[PLAN] {TRAIN_STEPS} steps/arm LR={LEARNING_RATE:.1e} "
        f"measures={MEASURE_STEPS}"
    )
    data = g21.load_data()
    run(data)


if __name__ == "__main__":
    main()
