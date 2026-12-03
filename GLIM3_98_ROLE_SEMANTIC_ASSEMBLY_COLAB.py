#!/usr/bin/env python3
"""GLIM3_98: role-preserving binary semantic assembly on the GLIM3_31 anchor.

The final context layer receives one extra binary projection.  Both arms pay
the same parameter and XNOR budget.  The control assembles current|current;
the candidate assembles current|remembered for the proven 4/16 horizons.
No prototype bottleneck, matched-context loss, or recurrent state is added.
"""

import argparse
import gc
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
import GLIM3_30_COLAB as g30
import GLIM3_61_COLAB as g61
import GLIM3_91_COLAB as g91
import GLIM3_92B_COLAB as g92b
import GLIM3_97_MATCHED_CONTEXT_CREDIT_COLAB as g97


CODE_VERSION = "GLIM3_98"
RESULTS_PATH = os.environ.get(
    "GLIM3_98_RESULTS",
    "/content/drive/MyDrive/glim3_98_role_semantic_assembly_results.json",
)
CHECKPOINT_TEMPLATE = os.environ.get(
    "GLIM3_98_CHECKPOINT_TEMPLATE",
    "/content/drive/MyDrive/glim3_98_{arm}_step5500.pt",
)

SOURCE_TOTAL_STEPS = 5_000
TRAIN_STEPS = 500
TOTAL_STEPS = SOURCE_TOTAL_STEPS + TRAIN_STEPS
MEASURE_STEPS = (0, 250, 500)
MID_EVAL_WINDOWS = 256
FINAL_EVAL_WINDOWS = 512
ACTIVE_HORIZONS = (4, 16)
LEARNING_RATE = 1.0e-5
ASSEMBLY_FINAL_SCALE = 1.0 / 8.0
ASSEMBLY_WARMUP_STEPS = 250
DIAGNOSTIC_WINDOWS = 16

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
ROLE_DISAGREEMENT_GATE = 0.10
SIGN_FLIP_GATE = 0.001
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


class RoleSemanticAssemblyLayer(g28.MaskedXNORRelationLayer):
    """Assemble exact temporal roles into one six-bit semantic word."""

    def __init__(self, dim, source_mode, active_horizons=ACTIVE_HORIZONS):
        super().__init__(dim, active_horizons)
        if source_mode not in {"current_control", "temporal_roles"}:
            raise ValueError(f"unknown role source: {source_mode}")
        self.source_mode = source_mode
        self.active_horizons = tuple(active_horizons)
        self.active_indices = tuple(
            index
            for index, horizon in enumerate(g21.TIME_HORIZONS)
            if horizon in self.active_horizons
        )
        self.active_dim = len(self.active_indices) * self.horizon_dim
        self.role_projection = g21.BitSliceLinear(
            2 * self.active_dim, self.active_dim
        )
        self.assembly_scale = 0.0
        self.collect_assembly_diagnostics = False
        self._last_assembly_debug = None

    def _active_word(self, word):
        lanes = []
        for index in self.active_indices:
            start = index * self.horizon_dim
            lanes.append(word[..., start : start + self.horizon_dim])
        return torch.cat(lanes, dim=-1)

    def _scatter_active(self, active, reference):
        message = torch.zeros_like(reference)
        cursor = 0
        for index in self.active_indices:
            start = index * self.horizon_dim
            end = start + self.horizon_dim
            message[..., start:end] = active[
                ..., cursor : cursor + self.horizon_dim
            ]
            cursor += self.horizon_dim
        return message

    def _assembly_message(self, current, memory):
        current_role = g21.hard_sign(self._active_word(current))
        remembered_role = g21.hard_sign(self._active_word(memory))
        second_role = (
            remembered_role
            if self.source_mode == "temporal_roles"
            else current_role
        )
        source = torch.cat((current_role, second_role), dim=-1)
        active_message = self.role_projection(source)
        message = self._scatter_active(active_message, current)
        return message, current_role, second_role

    def _apply_context(self, current, memory):
        base_updated, read_gate = super()._apply_context(current, memory)
        message, current_role, second_role = self._assembly_message(current, memory)
        updated = g21.fixed_word(
            base_updated + float(self.assembly_scale) * message
        )
        if self.collect_assembly_diagnostics:
            self._last_assembly_debug = {
                "role_disagreement": (
                    current_role != second_role
                ).detach().float().mean().cpu(),
                "message_positive": (message.detach() > 0).float().mean().cpu(),
                "sign_flip": (
                    (updated.detach() >= 0) != (base_updated.detach() >= 0)
                ).float().mean().cpu(),
                "scale": float(self.assembly_scale),
            }
        return updated, read_gate


def _replace_final_layer(model, source_mode):
    base_layer = model.context_layers[-1]
    layer = RoleSemanticAssemblyLayer(
        model.dim, source_mode, ACTIVE_HORIZONS
    ).to(g21.DEVICE)
    incompatible = layer.load_state_dict(base_layer.state_dict(), strict=False)
    expected_missing = {
        "role_projection.weight",
        "role_projection.bias",
    }
    if set(incompatible.missing_keys) != expected_missing:
        raise AssertionError(
            f"unexpected assembly missing keys: {incompatible.missing_keys}"
        )
    if incompatible.unexpected_keys:
        raise AssertionError(
            f"unexpected assembly state keys: {incompatible.unexpected_keys}"
        )
    model.context_layers[-1] = layer
    return layer


def _build(data, payload, arm):
    torch.manual_seed(SEED + 98001)
    model, probe = g30._build_model(data, payload)
    if arm == "control":
        source_mode = "current_control"
    elif arm == "role_assembly":
        source_mode = "temporal_roles"
    else:
        raise ValueError(f"unknown arm: {arm}")
    _replace_final_layer(model, source_mode)
    return model, probe


def _make_optimizers(model, probe, data, payload):
    core_optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.01
    )
    probe_optimizer = torch.optim.AdamW(
        probe.parameters(), lr=LEARNING_RATE, weight_decay=0.01
    )
    source_model, _ = g30._build_model(data, payload)
    copied, source_parameters = g61._copy_optimizer_state_by_name(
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
        "restored_parameter_states": int(copied),
        "source_parameter_tensors": int(source_parameters),
        "new_parameter_tensors": 2,
    }


def _set_assembly_scale(model, local_step):
    fraction = min(1.0, max(0.0, local_step / ASSEMBLY_WARMUP_STEPS))
    scale = ASSEMBLY_FINAL_SCALE * fraction
    layer = model.context_layers[-1]
    if not isinstance(layer, RoleSemanticAssemblyLayer):
        raise AssertionError("assembly scale applied to wrong layer")
    layer.assembly_scale = float(scale)
    return float(scale)


@torch.inference_mode()
def _assembly_diagnostics(model, data):
    layer = model.context_layers[-1]
    if not isinstance(layer, RoleSemanticAssemblyLayer):
        raise AssertionError("assembly diagnostics found wrong layer")
    starts = data.val_starts[:DIAGNOSTIC_WINDOWS]
    x, _ = g21.pack_batch(starts, data.val_ids)
    state = model.encode_ids(x)
    for prefix_layer in model.context_layers[:-1]:
        state = prefix_layer(state)
    layer.collect_assembly_diagnostics = True
    try:
        layer(state)
        debug = layer._last_assembly_debug
    finally:
        layer.collect_assembly_diagnostics = False
        layer._last_assembly_debug = None
    if debug is None:
        raise AssertionError("assembly layer emitted no diagnostics")
    return {
        key: float(value.item()) if torch.is_tensor(value) else float(value)
        for key, value in debug.items()
    }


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
        SEED + 98004,
    )
    prefix = g22.prefix_dependency(model, data)
    order = g24.order_dependency(model, data)
    semantic = g91.semantic_continuation_metric(model, semantic_pairs)
    runs, generation = g21.packed_generation_set21(
        model, data, f"98-{arm}-{SOURCE_TOTAL_STEPS + local_step}"
    )
    decode_grid = (
        g92b._decode_grid(model, probe, data, f"98-{arm}-{local_step}")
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
        "assembly": _assembly_diagnostics(model, data),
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
            "architecture": "short_horizon_xnor_final_role_assembly",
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
        },
        path,
    )
    return path


def _train_arm(arm, data, payload, starts, semantic_pairs):
    model, probe = _build(data, payload, arm)
    core_optimizer, probe_optimizer, scaler, optimizer_restore = _make_optimizers(
        model, probe, data, payload
    )
    g21.verify_binary_invariants(model, len(data.char2idx))
    _set_assembly_scale(model, 0)
    measurements = [_measure(model, probe, data, semantic_pairs, 0, arm)]
    history = []
    started = time.perf_counter()
    stopped_early = False

    model.train()
    probe.train()
    for step, offset in enumerate(range(0, len(starts), g21.BATCH_SIZE), start=1):
        if step > TRAIN_STEPS:
            break
        scale = _set_assembly_scale(model, step)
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
        if not torch.isfinite(core_grad).item() or not torch.isfinite(probe_grad).item():
            raise FloatingPointError(f"{arm} non-finite gradient at step {step}")
        g21.clamp_binary_latents(model)

        if step == 1 or step % 10 == 0:
            assembly_grad = model.context_layers[-1].role_projection.weight.grad
            history.append(
                {
                    "local_step": int(step),
                    "core_loss": float(core_loss.item()),
                    "probe_loss": float(probe_loss.item()),
                    "assembly_scale": float(scale),
                    "core_grad": float(core_grad),
                    "probe_grad": float(probe_grad),
                    "assembly_grad_abs_mean": float(
                        assembly_grad.detach().abs().mean().item()
                    ) if assembly_grad is not None else 0.0,
                }
            )
        if step == 1 or step % 100 == 0:
            elapsed = time.perf_counter() - started
            rate = step / max(elapsed, 1e-6)
            eta = (TRAIN_STEPS - step) / max(rate, 1e-6) / 60
            print(
                f"[98-TRAIN/{arm}] {step}/{TRAIN_STEPS} "
                f"core={core_loss.item():.4f} scale={scale:.4f} "
                f"grad={float(core_grad):.3f} ETA={eta:.1f}m"
            )

        if step in MEASURE_STEPS[1:]:
            measurement = _measure(model, probe, data, semantic_pairs, step, arm)
            measurements.append(measurement)
            print(
                f"[98-CHECK/{arm}/{step}] "
                f"BPC={measurement['validation']['glim_bpc']:.4f} "
                f"semantic={measurement['semantic_continuation']['margin_bpc']:+.4f} "
                f"repeat4={measurement['generation']['repeat4']:.4f} "
                f"role={measurement['assembly']['role_disagreement']:.3f} "
                f"flip={measurement['assembly']['sign_flip']:.3f}"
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
            generation = measurement["generation"]
            if step < TRAIN_STEPS and (
                generation["repeat4"] > CATASTROPHIC_REPEAT
                or generation["cycle"] > CATASTROPHIC_CYCLE
            ):
                print(f"[98-EARLY-STOP/{arm}] catastrophic orbit at {step}")
                stopped_early = True
                break
            model.train()
            probe.train()

    checkpoint = None
    if not stopped_early and measurements[-1]["local_step"] == TRAIN_STEPS:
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
        "checkpoint": checkpoint,
        "stopped_early": stopped_early,
        "optimizer_restore": optimizer_restore,
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }
    del model, probe, core_optimizer, probe_optimizer, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _compare(control, candidate, source_final):
    control_initial = control["measurements"][0]
    candidate_initial = candidate["measurements"][0]
    control_final = control["measurements"][-1]
    candidate_final = candidate["measurements"][-1]
    complete = (
        not control["stopped_early"]
        and not candidate["stopped_early"]
        and control_final["local_step"] == TRAIN_STEPS
        and candidate_final["local_step"] == TRAIN_STEPS
    )
    control_sem0 = float(control_initial["semantic_continuation"]["margin_bpc"])
    candidate_sem0 = float(candidate_initial["semantic_continuation"]["margin_bpc"])
    control_sem = float(control_final["semantic_continuation"]["margin_bpc"])
    candidate_sem = float(candidate_final["semantic_continuation"]["margin_bpc"])
    semantic_gain = candidate_sem - control_sem
    semantic_did = (candidate_sem - candidate_sem0) - (control_sem - control_sem0)
    control_bpc = float(control_final["validation"]["glim_bpc"])
    candidate_bpc = float(candidate_final["validation"]["glim_bpc"])
    source_bpc = float(source_final["validation"]["glim_bpc"])
    prefix_delta = float(
        candidate_final["prefix_dependency"]["prefix_dependency_bpc"]
        - control_final["prefix_dependency"]["prefix_dependency_bpc"]
    )
    order_delta = float(
        candidate_final["order_dependency"]["order_dependency_bpc"]
        - control_final["order_dependency"]["order_dependency_bpc"]
    )
    generation = candidate_final["generation"]
    diagnostics = candidate_final["assembly"]
    gates = {
        "completed_pair": bool(complete),
        "semantic_final_gain": semantic_gain >= SEMANTIC_FINAL_GAIN_GATE,
        "semantic_difference_in_differences": semantic_did >= SEMANTIC_DID_GATE,
        "bpc_vs_control": candidate_bpc - control_bpc <= BPC_COST_GATE,
        "bpc_vs_source": candidate_bpc - source_bpc <= SOURCE_BPC_COST_GATE,
        "prefix_retained": prefix_delta >= -PREFIX_DROP_GATE,
        "order_retained": order_delta >= -ORDER_DROP_GATE,
        "repeat4": generation["repeat4"] <= REPEAT4_GATE,
        "cycle": generation["cycle"] <= CYCLE_GATE,
        "cross6": generation["cross6"] <= CROSS6_GATE,
        "unique": generation["unique"] >= UNIQUE_GATE,
        "role_activity": diagnostics["role_disagreement"] >= ROLE_DISAGREEMENT_GATE,
        "assembly_activity": diagnostics["sign_flip"] >= SIGN_FLIP_GATE,
        "parameter_match": control["parameters"] == candidate["parameters"],
    }
    passed = all(gates.values())
    verdict = (
        "ROLE_SEMANTIC_ASSEMBLY_PASS"
        if passed
        else "ROLE_SEMANTIC_ASSEMBLY_FAIL"
    )
    next_step = (
        "confirm the role assembly on unseen second-50M data"
        if passed
        else "close direct role-pair sidecar; semantic assembly needs a persistent relational state"
    )
    return {
        "semantic_final_gain_bpc": float(semantic_gain),
        "semantic_difference_in_differences_bpc": float(semantic_did),
        "bpc_delta_vs_control": float(candidate_bpc - control_bpc),
        "bpc_delta_vs_source": float(candidate_bpc - source_bpc),
        "prefix_delta": float(prefix_delta),
        "order_delta": float(order_delta),
        "gates": gates,
        "verdict": verdict,
        "next": next_step,
    }


def run(data):
    payload, source_result, source_final = g91._load_source(data)
    semantic_pairs = g91._build_semantic_pairs(data)
    starts = g97._sample_training_starts(data)
    print(
        f"[SOURCE-98] {g91.SOURCE_CHECKPOINT_PATH} "
        f"BPC={source_final['validation']['glim_bpc']:.4f} strict-load=PASS"
    )
    arms = {}
    for arm in ("control", "role_assembly"):
        print(f"\n[98-ARM] {arm}")
        arms[arm] = _train_arm(arm, data, payload, starts, semantic_pairs)
    comparison = _compare(arms["control"], arms["role_assembly"], source_final)
    final = arms["role_assembly"]["measurements"][-1]
    active_dim = 2 * (g21.BINARY_DIM // len(g21.TIME_HORIZONS))
    additional_xnor = 2 * active_dim * active_dim
    result = {
        "code_version": CODE_VERSION,
        "question": "Can exact current|remembered roles form a useful binary semantic assembly?",
        "source": {
            "checkpoint": g91.SOURCE_CHECKPOINT_PATH,
            "result": g91.SOURCE_RESULTS_PATH,
            "bpc": float(source_final["validation"]["glim_bpc"]),
        },
        "branch": {
            "placement": "final_context_layer_only",
            "active_horizons": list(ACTIVE_HORIZONS),
            "control_source": "current|current",
            "candidate_source": "current|remembered",
            "projection": f"BitSliceLinear({2 * active_dim}->{active_dim})",
            "final_scale": ASSEMBLY_FINAL_SCALE,
            "warmup_steps": ASSEMBLY_WARMUP_STEPS,
            "additional_recurrent_state_bits": 0,
            "additional_xnor_eligible_ops_per_token": int(additional_xnor),
            "actual_packed_assembly_xnor": 0,
        },
        "arms": arms,
        "comparison": comparison,
        "verdict": comparison["verdict"],
        "next": comparison["next"],
        "claims": {
            "external_pretrained_model_used": False,
            "glim_frame_input_output_preserved": True,
            "packed_output_binary_executed": True,
            "packed_core_executed": 0,
            "speed_superiority_claimed": False,
            "semantic_success_claimed": comparison["verdict"].endswith("PASS"),
        },
    }
    _atomic_json_dump(result, RESULTS_PATH)

    control = arms["control"]["measurements"][-1]
    print("\n" + "=" * 118)
    print("GLIM3 98 - ROLE-PRESERVING BINARY SEMANTIC ASSEMBLY VERDICT")
    print("=" * 118)
    print(
        f"BPC control={control['validation']['glim_bpc']:.4f} "
        f"candidate={final['validation']['glim_bpc']:.4f} "
        f"delta={comparison['bpc_delta_vs_control']:+.4f}"
    )
    print(
        f"semantic control={control['semantic_continuation']['margin_bpc']:+.4f} "
        f"candidate={final['semantic_continuation']['margin_bpc']:+.4f} "
        f"gain={comparison['semantic_final_gain_bpc']:+.4f} "
        f"DID={comparison['semantic_difference_in_differences_bpc']:+.4f}"
    )
    print(
        f"prefix delta={comparison['prefix_delta']:+.4f} "
        f"order delta={comparison['order_delta']:+.4f} "
        f"repeat4={final['generation']['repeat4']:.4f}"
    )
    print(
        f"role-disagreement={final['assembly']['role_disagreement']:.3f} "
        f"assembly-flip={final['assembly']['sign_flip']:.3f} "
        f"additional-XNOR={additional_xnor}/tok packed=0"
    )
    print(f"[GATES] {comparison['gates']}")
    print(f"[VERDICT] {comparison['verdict']}")
    print(f"[NEXT] {comparison['next']}")
    print(f"[SAVE] {RESULTS_PATH}")
    return result


def _self_test():
    torch.manual_seed(SEED + 98099)
    control = RoleSemanticAssemblyLayer(64, "current_control", ACTIVE_HORIZONS)
    candidate = RoleSemanticAssemblyLayer(64, "temporal_roles", ACTIVE_HORIZONS)
    candidate.load_state_dict(control.state_dict(), strict=True)
    current = g21.fixed_word(torch.randn(2, 9, 64))
    memory = g21.fixed_word(torch.randn(2, 9, 64))
    with torch.no_grad():
        control_message, c0, m0 = control._assembly_message(current, memory)
        candidate_message, c1, m1 = candidate._assembly_message(current, memory)
    if not torch.equal(c0, m0):
        raise AssertionError("control did not duplicate the current role")
    if torch.equal(c1, m1):
        raise AssertionError("candidate erased the remembered role")
    if torch.equal(control_message, candidate_message):
        raise AssertionError("role assembly produced no causal contrast")
    candidate.assembly_scale = ASSEMBLY_FINAL_SCALE
    candidate.train()
    output = candidate(current)
    loss = output.square().mean()
    loss.backward()
    gradient = candidate.role_projection.weight.grad
    if gradient is None or not torch.isfinite(gradient).all() or gradient.abs().sum() == 0:
        raise AssertionError("role assembly lost its binary gradient")
    candidate.eval()
    with torch.no_grad():
        full = candidate(current)
        cache = None
        stepped = []
        for position in range(current.size(1)):
            value, cache, _ = candidate.step(current[:, position], cache=cache)
            stepped.append(value)
        stepped = torch.stack(stepped, dim=1)
    error = float((full.float() - stepped.float()).abs().max().item())
    if error > 1e-5:
        raise AssertionError(f"role assembly full/step mismatch: {error:.3e}")
    print(
        f"[SELF-TEST] role-contrast=PASS gradient=PASS full-step={error:.2e}"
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
    print("[MODE] paired final-layer role semantic assembly; ordinary CE only")
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    print(
        f"[PLAN] {TRAIN_STEPS} steps/arm LR={LEARNING_RATE:.1e} "
        f"scale={ASSEMBLY_FINAL_SCALE:.3f} warmup={ASSEMBLY_WARMUP_STEPS}"
    )
    data = g21.load_data()
    run(data)


if __name__ == "__main__":
    main()
