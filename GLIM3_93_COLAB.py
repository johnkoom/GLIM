#!/usr/bin/env python3
"""GLIM3_93: R-derived role-separated late binary relation sidecar.

The GLIM3_31 recurrent body stays intact. Only the final context layer receives
one matched BitSliceLinear sidecar after its existing update. The candidate
preserves current and remembered temporal roles; the control performs identical
work with current repeated in both roles.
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
import GLIM3_91_COLAB as g91


CODE_VERSION = "GLIM3_93"
SOURCE_CHECKPOINT_PATH = os.environ.get(
    "GLIM3_93_SOURCE_CHECKPOINT",
    "/content/drive/MyDrive/glim3_31_short_relation_step5000.pt",
)
SOURCE_RESULTS_PATH = os.environ.get(
    "GLIM3_93_SOURCE_RESULTS",
    "/content/drive/MyDrive/glim3_31_short_relation_5k_results.json",
)
RESULTS_PATH = os.environ.get(
    "GLIM3_93_RESULTS",
    "/content/drive/MyDrive/glim3_93_late_role_geometry_results.json",
)
CHECKPOINT_TEMPLATE = os.environ.get(
    "GLIM3_93_CHECKPOINT_TEMPLATE",
    "/content/drive/MyDrive/glim3_93_{arm}_step5500.pt",
)

SOURCE_TOTAL_STEPS = 5_000
TRAIN_STEPS = 500
TOTAL_STEPS = SOURCE_TOTAL_STEPS + TRAIN_STEPS
MEASURE_STEPS = (0, 250, 500)
ACTIVE_HORIZONS = (4, 16)
LEARNING_RATE = 1.0e-5
ROLE_SCALE = 1.0 / 8.0
WARMUP_STEPS = 100
SEED = g21.SEED


def _atomic_json_dump(payload, path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


class LateRoleGeometryLayer(g28.MaskedXNORRelationLayer):
    """Keep the anchor update and add one role-separated relation at the end."""

    def __init__(self, dim, source_mode, active=False):
        super().__init__(dim, ACTIVE_HORIZONS)
        if source_mode not in {"repeated_current", "temporal_roles"}:
            raise ValueError(f"unknown role source: {source_mode}")
        self.source_mode = source_mode
        self.active = bool(active)
        self.role_scale = 0.0
        self.collect_role_diagnostics = False
        self._last_role_debug = None
        if self.active:
            self.role_projection = g21.BitSliceLinear(3 * dim, dim)

    def _role_source(self, current, memory):
        second = memory if self.source_mode == "temporal_roles" else current
        interaction = self._horizon_bind(current, second)
        source = torch.cat(
            (g21.fixed_word(current), g21.fixed_word(second), interaction),
            dim=-1,
        )
        return source, second, interaction

    def _apply_context(self, current, memory):
        updated, read_gate = g28.MaskedXNORRelationLayer._apply_context(
            self, current, memory
        )
        if not self.active:
            return updated, read_gate
        source, second, interaction = self._role_source(current, memory)
        relation_word = self.role_projection(source)
        updated = g21.fixed_word(updated + self.role_scale * relation_word)
        if self.collect_role_diagnostics:
            self._last_role_debug = {
                "role_disagreement": (
                    g21.hard_sign(current) != g21.hard_sign(second)
                ).detach().float().mean().cpu(),
                "interaction_positive": (interaction > 0).detach().float().mean().cpu(),
                "word_abs_mean": relation_word.detach().abs().float().mean().cpu(),
                "word_nonzero": (relation_word.detach() != 0).float().mean().cpu(),
            }
        return updated, read_gate


def _load_base_state(layer, base_layer):
    incompatible = layer.load_state_dict(base_layer.state_dict(), strict=False)
    expected = (
        {"role_projection.weight", "role_projection.bias"}
        if layer.active
        else set()
    )
    if set(incompatible.missing_keys) != expected or incompatible.unexpected_keys:
        raise AssertionError(
            f"late-role checkpoint mismatch: missing={incompatible.missing_keys} "
            f"unexpected={incompatible.unexpected_keys}"
        )


def _replace_final_layer(model, source_mode):
    layers = []
    last = len(model.context_layers) - 1
    for index, base_layer in enumerate(model.context_layers):
        layer = LateRoleGeometryLayer(
            model.dim, source_mode, active=index == last
        ).to(g21.DEVICE)
        _load_base_state(layer, base_layer)
        layers.append(layer)
    model.context_layers = nn.ModuleList(layers)


def _build_arm(data, payload, arm):
    torch.manual_seed(SEED + 93001)
    model, probe = g30._build_model(data, payload)
    if arm == "control":
        source_mode = "repeated_current"
    elif arm == "late_role_geometry":
        source_mode = "temporal_roles"
    else:
        raise ValueError(f"unknown arm: {arm}")
    torch.manual_seed(SEED + 93002)
    _replace_final_layer(model, source_mode)
    return model, probe


def _active_layer(model):
    active = [
        layer
        for layer in model.context_layers
        if isinstance(layer, LateRoleGeometryLayer) and layer.active
    ]
    if len(active) != 1:
        raise AssertionError(f"expected one active late-role layer, found {len(active)}")
    return active[0]


def _set_role_scale(model, local_step):
    fraction = min(max(int(local_step), 0) / WARMUP_STEPS, 1.0)
    scale = ROLE_SCALE * fraction
    _active_layer(model).role_scale = scale
    return scale


def _selected_role_signs(model):
    layer = _active_layer(model)
    return g21.hard_sign(layer.role_projection.weight).detach().cpu().reshape(-1)


def _role_sign_flip(source_signs, model):
    current = _selected_role_signs(model)
    value = float((source_signs != current).float().mean().item())
    return {
        "prototype": value,
        "mixer": value,
        "combined": value,
        "selected_signs": int(current.numel()),
    }


def _role_diagnostics(model, data):
    layer = _active_layer(model)
    starts = data.val_starts[: g91.COMPOSER_DIAGNOSTIC_WINDOWS]
    x, _ = g21.pack_batch(starts, data.val_ids)
    layer.collect_role_diagnostics = True
    model.eval()
    with torch.inference_mode():
        with g21.autocast_ctx():
            model(x)
    debug = layer._last_role_debug
    layer.collect_role_diagnostics = False
    layer._last_role_debug = None
    if debug is None:
        raise AssertionError("late-role layer did not emit diagnostics")
    mean = {key: float(value.item()) for key, value in debug.items()}
    return {"layers": [mean], "mean": mean}


def _measure(model, probe, data, semantic_pairs, local_step, source_signs, arm):
    role_scale = _set_role_scale(model, local_step)
    windows = (
        g91.FINAL_EVAL_WINDOWS if local_step == TRAIN_STEPS else g91.MID_EVAL_WINDOWS
    )
    model.eval()
    probe.eval()
    validation = g21.evaluate(
        model, probe, data.val_starts, data.val_ids, windows, SEED + 93004
    )
    prefix = g22.prefix_dependency(model, data)
    order = g24.order_dependency(model, data)
    semantic = g91.semantic_continuation_metric(model, semantic_pairs)
    runs, generation = g21.packed_generation_set21(
        model, data, f"93-{arm}-{SOURCE_TOTAL_STEPS + local_step}"
    )
    return {
        "local_step": local_step,
        "total_step": SOURCE_TOTAL_STEPS + local_step,
        "validation": validation,
        "prefix_dependency": prefix,
        "order_dependency": order,
        "semantic_continuation": semantic,
        "condition_enabled": role_scale,
        "composer_sign_flip": _role_sign_flip(source_signs, model),
        "composer_diagnostics": _role_diagnostics(model, data),
        "generation": generation,
        "runs": runs,
    }


def _save_checkpoint(arm, model, probe, optimizers, scaler, data, measurements, history):
    core_optimizer, probe_optimizer = optimizers
    path = CHECKPOINT_TEMPLATE.format(arm=arm)
    torch.save(
        {
            "code_version": CODE_VERSION,
            "architecture": f"short_horizon_xnor_plus_{arm}_late_role_geometry",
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
        },
        path,
    )
    return path


def _train_arm(arm, data, payload, sampled_starts, semantic_pairs):
    torch.manual_seed(SEED + 93010)
    model, probe = _build_arm(data, payload, arm)
    source_signs = _selected_role_signs(model)
    g21.verify_binary_invariants(model, len(data.char2idx))
    core_optimizer, probe_optimizer, scaler, optimizer_audit = g91._make_optimizers(
        model, probe, data, payload
    )
    measurements = [_measure(model, probe, data, semantic_pairs, 0, source_signs, arm)]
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
        role_scale = _set_role_scale(model, step)
        core_optimizer.zero_grad(set_to_none=True)
        probe_optimizer.zero_grad(set_to_none=True)
        with g21.autocast_ctx():
            logits, states = model(x, return_states=True)
            core_loss = g21.training_cross_entropy(logits, y)
            probe_states = states[:, g21.PROBE_STRIDE - 1 :: g21.PROBE_STRIDE]
            probe_targets = y[:, g21.PROBE_STRIDE - 1 :: g21.PROBE_STRIDE]
            probe_loss = g21.training_cross_entropy(probe(probe_states), probe_targets)
            total_loss = core_loss + probe_loss
        if not torch.isfinite(total_loss).item():
            raise FloatingPointError(f"{arm} non-finite loss at step {step}")
        if g21.USE_SCALER:
            scaler.scale(total_loss).backward()
            scaler.unscale_(core_optimizer)
            scaler.unscale_(probe_optimizer)
            core_grad = torch.nn.utils.clip_grad_norm_(model.parameters(), g21.MAX_GRAD_NORM)
            probe_grad = torch.nn.utils.clip_grad_norm_(probe.parameters(), g21.MAX_GRAD_NORM)
            scaler.step(core_optimizer)
            scaler.step(probe_optimizer)
            scaler.update()
        else:
            total_loss.backward()
            core_grad = torch.nn.utils.clip_grad_norm_(model.parameters(), g21.MAX_GRAD_NORM)
            probe_grad = torch.nn.utils.clip_grad_norm_(probe.parameters(), g21.MAX_GRAD_NORM)
            core_optimizer.step()
            probe_optimizer.step()
        if not torch.isfinite(core_grad).item() or not torch.isfinite(probe_grad).item():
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
                    "role_scale": role_scale,
                }
            )
        if step == 1 or step % 100 == 0:
            elapsed = time.perf_counter() - started
            rate = step / max(elapsed, 1e-6)
            eta = (TRAIN_STEPS - step) / max(rate, 1e-6) / 60
            print(
                f"[93-TRAIN/{arm}] {step}/{TRAIN_STEPS} "
                f"core={core_loss.item():.4f} probe={probe_loss.item():.4f} "
                f"grad={float(core_grad):.3f} scale={role_scale:.5f} ETA={eta:.1f}m"
            )

        if step in MEASURE_STEPS[1:]:
            measurement = _measure(
                model, probe, data, semantic_pairs, step, source_signs, arm
            )
            measurements.append(measurement)
            validation = measurement["validation"]
            semantic = measurement["semantic_continuation"]
            generation = measurement["generation"]
            print(
                f"[93-CHECK/{arm}/{step}] BPC={validation['glim_bpc']:.4f} "
                f"semantic={semantic['margin_bpc']:+.4f} "
                f"repeat4={generation['repeat4']:.4f} "
                f"sign-flip={measurement['composer_sign_flip']['combined']:.5f}"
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
                generation["repeat4"] > g91.CATASTROPHIC_REPEAT
                or generation["cycle"] > g91.CATASTROPHIC_CYCLE
            ):
                print(f"[93-EARLY-STOP/{arm}] catastrophic orbit at step {step}")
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
            (core_optimizer, probe_optimizer),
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


def _configure_shared_harness():
    g91.CODE_VERSION = CODE_VERSION
    g91.SOURCE_CHECKPOINT_PATH = SOURCE_CHECKPOINT_PATH
    g91.SOURCE_RESULTS_PATH = SOURCE_RESULTS_PATH
    g91.RESULTS_PATH = RESULTS_PATH
    g91.CHECKPOINT_TEMPLATE = CHECKPOINT_TEMPLATE
    g91.SOURCE_TOTAL_STEPS = SOURCE_TOTAL_STEPS
    g91.TRAIN_STEPS = TRAIN_STEPS
    g91.TOTAL_STEPS = TOTAL_STEPS
    g91.MEASURE_STEPS = MEASURE_STEPS
    g91.LEARNING_RATE = LEARNING_RATE


def run(data):
    _configure_shared_harness()
    payload, _, source_final = g91._load_source(data)
    sampled_starts, overlap = g91._sample_new_training_starts(data)
    semantic_pairs = g91._build_semantic_pairs(data)
    print(
        f"[SOURCE-93] {SOURCE_CHECKPOINT_PATH} "
        f"BPC={source_final['validation']['glim_bpc']:.4f} "
        f"repeat4={source_final['generation']['repeat4']:.4f} strict-load=PASS"
    )

    arms = {}
    for arm in ("control", "late_role_geometry"):
        print(f"\n[93-ARM] {arm}")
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

    verdict91, next91, gates, comparison = g91._classify(
        arms["control"], arms["late_role_geometry"], source_final
    )
    if verdict91 == "RELATION_CONDITIONED_COMPOSER_PASS":
        verdict = "LATE_ROLE_GEOMETRY_PASS"
        next_step = "fresh-seed confirmation before any deeper-body insertion"
    elif verdict91 == "RELATION_CONDITIONED_COMPOSER_RUNTIME_FAIL":
        verdict = "LATE_ROLE_GEOMETRY_RUNTIME_FAIL"
        next_step = "repair runtime only; do not interpret the formula"
    elif verdict91 == "RELATION_COMPOSER_OPTIMIZATION_STALLED":
        verdict = "LATE_ROLE_GEOMETRY_OPTIMIZATION_STALLED"
        next_step = "reject the credit path and preserve GLIM3_31"
    elif verdict91 == "RELATION_CONDITIONED_COMPOSER_TRADEOFF":
        verdict = "LATE_ROLE_GEOMETRY_TRADEOFF"
        next_step = "reject this sidecar and preserve GLIM3_31"
    else:
        verdict = "LATE_ROLE_GEOMETRY_REJECT"
        next_step = "close this R-derived late relation formula"

    candidate_model, _ = _build_arm(data, payload, "late_role_geometry")
    active = _active_layer(candidate_model)
    new_parameters = sum(p.numel() for p in active.role_projection.parameters())
    candidate_parameters = sum(p.numel() for p in candidate_model.parameters())
    base_parameters = candidate_parameters - new_parameters
    additional_xnor = 3 * g21.BINARY_DIM * g21.BINARY_DIM * g21.WORD_BITS
    del candidate_model, active

    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Does a late current|memory|XNOR role geometry improve continuation "
            "meaning without changing the GLIM3_31 recurrent body?"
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
            "existing_body_parameter_schema_changed": 0,
            "recurrent_cache_changed": 0,
            "output_register_changed": 0,
            "new_state_bits_per_stream": 0,
            "warmup_steps": WARMUP_STEPS,
        },
        "branch": {
            "name": "R-derived role-separated late binary relation sidecar",
            "control_source": "current|current|XNOR(current,current)",
            "candidate_source": "current|memory|XNOR(current,memory)",
            "active_layer": "final context layer only",
            "fusion": "dyadic 1/8 residual after the existing final-layer update",
            "new_parameters_per_arm": new_parameters,
            "parameter_ratio_vs_anchor": new_parameters / max(base_parameters, 1),
            "additional_xnor_eligible_ops_per_token": additional_xnor,
            "actual_packed_relation_xnor": 0,
        },
        "source": source_final,
        "arms": arms,
        "comparison": comparison,
        "gates": gates,
        "verdict": verdict,
        "next": next_step,
        "claims": {
            "packed_core_executed": 0,
            "backward_calls_per_arm": TRAIN_STEPS,
            "speed_superiority_claimed": False,
            "full_reasoning_claimed": False,
        },
    }
    _atomic_json_dump(result, RESULTS_PATH)

    control_final = arms["control"]["measurements"][-1]
    candidate_final = arms["late_role_geometry"]["measurements"][-1]
    print("\n" + "=" * 118)
    print("GLIM3 93 - R-DERIVED LATE ROLE GEOMETRY VERDICT")
    print("=" * 118)
    print(
        f"BPC control={control_final['validation']['glim_bpc']:.4f} "
        f"candidate={candidate_final['validation']['glim_bpc']:.4f} "
        f"delta-control={comparison['bpc_delta_candidate_minus_control']:+.4f} "
        f"delta-source={comparison['bpc_delta_candidate_minus_source']:+.4f}"
    )
    print(
        f"semantic control={control_final['semantic_continuation']['margin_bpc']:+.4f} "
        f"candidate={candidate_final['semantic_continuation']['margin_bpc']:+.4f} "
        f"gain={comparison['semantic_final_gain_bpc']:+.4f} "
        f"DID={comparison['semantic_difference_in_differences_bpc']:+.4f}"
    )
    print(
        f"repeat4={candidate_final['generation']['repeat4']:.4f} "
        f"cycle={candidate_final['generation']['cycle']:.4f} "
        f"new-params={new_parameters:,} ({new_parameters / max(base_parameters, 1):.3%}) "
        f"additional-XNOR={additional_xnor:,}/tok executed-packed=0"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    return result


def _self_test():
    torch.manual_seed(93061)
    dim = 64
    base = g28.MaskedXNORRelationLayer(dim, ACTIVE_HORIZONS)
    torch.manual_seed(93062)
    control = LateRoleGeometryLayer(dim, "repeated_current", active=True)
    _load_base_state(control, base)
    torch.manual_seed(93062)
    candidate = LateRoleGeometryLayer(dim, "temporal_roles", active=True)
    _load_base_state(candidate, base)
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("paired late-role parameter counts differ")
    for key, value in control.state_dict().items():
        if not torch.equal(value, candidate.state_dict()[key]):
            raise AssertionError(f"paired initialization differs at {key}")

    current = g21.fixed_word(torch.randn(2, 7, dim))
    memory = g21.fixed_word(torch.randn(2, 7, dim))
    control.role_scale = ROLE_SCALE
    candidate.role_scale = ROLE_SCALE
    control_source, _, _ = control._role_source(current, memory)
    candidate_source, _, _ = candidate._role_source(current, memory)
    if torch.equal(control_source, candidate_source):
        raise AssertionError("temporal role source collapsed to repeated-current control")

    candidate.role_scale = 0.0
    with torch.inference_mode():
        base_output = base._apply_context(current, memory)[0]
        zero_output = candidate._apply_context(current, memory)[0]
    if not torch.equal(base_output, zero_output):
        raise AssertionError("zero-scale late sidecar changed the anchor")

    candidate.role_scale = ROLE_SCALE
    with torch.inference_mode():
        full = candidate(current)
        cache = None
        steps = []
        for position in range(current.size(1)):
            state, cache, _ = candidate.step(current[:, position], cache=cache)
            steps.append(state)
        stepped = torch.stack(steps, dim=1)
    error = float((full - stepped).abs().max().item())
    if error > 1e-5:
        raise AssertionError(f"late-role full/step mismatch: {error:.3e}")

    train_current = g21.fixed_word(torch.randn(2, 3, dim, requires_grad=True))
    train_memory = g21.fixed_word(torch.randn(2, 3, dim))
    candidate.zero_grad(set_to_none=True)
    candidate._apply_context(train_current, train_memory)[0].mean().backward()
    gradient = candidate.role_projection.weight.grad
    if gradient is None or not torch.isfinite(gradient).all():
        raise AssertionError("late-role projection received no finite gradient")
    added = sum(p.numel() for p in candidate.role_projection.parameters())
    print(
        f"[SELF-TEST-93] zero-scale-anchor=exact full-step={error:.2e} "
        f"added-params@D64={added:,} finite-gradient=PASS"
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
    print("[MODE] paired GLIM3_31 anchor: repeated-current control vs temporal-role late sidecar")
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    print(f"[PATH] checkpoint={SOURCE_CHECKPOINT_PATH}")
    print(
        f"[PLAN] {TRAIN_STEPS} steps/arm LR={LEARNING_RATE:.1e} "
        f"warmup={WARMUP_STEPS} measures={MEASURE_STEPS}"
    )
    data = g21.load_data()
    run(data)


if __name__ == "__main__":
    main()
