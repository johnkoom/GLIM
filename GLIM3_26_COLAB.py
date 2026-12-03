#!/usr/bin/env python3
"""GLIM3_26: horizon-level event arbitration for direct XNOR relations."""

import gc
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_21_COLAB as g21
import GLIM3_22_COLAB as g22
import GLIM3_24_COLAB as g24
import GLIM3_25_COLAB as g25


CODE_VERSION = "GLIM3_26"
SOURCE_CHECKPOINT_PATH = os.environ.get(
    "GLIM3_26_SOURCE_CHECKPOINT",
    "/content/drive/MyDrive/glim3_25_relation_winner.pt",
)
RESULTS_PATH = os.environ.get(
    "GLIM3_26_RESULTS",
    "/content/drive/MyDrive/glim3_26_horizon_event_results.json",
)
CHECKPOINT_PATH = os.environ.get(
    "GLIM3_26_CHECKPOINT",
    "/content/drive/MyDrive/glim3_26_relation_winner.pt",
)

TRAIN_STEPS = 250
EVAL_WINDOWS = 256
BPC_COST_GATE = 0.015
PREFIX_GAIN_GATE = 0.002
REPEAT4_GATE = 0.10
CYCLE_GATE = 0.20
CROSS6_GATE = 0.10
UNIQUE_GATE = 0.30
EVENT_STATE_BITS = g21.N_CONTEXT_LAYERS * g21.BINARY_DIM
SEED = g21.SEED


class HorizonEventXNORRelationLayer(g25.EventSelectiveXNORRelationLayer):
    """Apply the complete relation vector only in the most novel horizon."""

    @staticmethod
    def _events_from_signs(signs, previous):
        if previous is None:
            return torch.ones_like(signs)
        changed = (signs != previous).reshape(
            *signs.shape[:-1], len(g21.TIME_HORIZONS), -1
        )
        counts = changed.sum(dim=-1)
        winner = counts.argmax(dim=-1)
        gates = F.one_hot(
            winner, num_classes=len(g21.TIME_HORIZONS)
        ).to(signs.dtype)
        return gates.unsqueeze(-1).expand_as(changed).reshape_as(signs)

    @classmethod
    def _sequence_event(cls, current):
        signs = g21.hard_sign(current)
        event = torch.ones_like(signs)
        if current.size(1) > 1:
            event[:, 1:] = cls._events_from_signs(
                signs[:, 1:], signs[:, :-1]
            )
        return event

    def step(self, current, identity=None, cache=None, return_diagnostics=False):
        del identity
        if cache is None:
            base_cache = None
            previous_sign = None
        else:
            if not isinstance(cache, tuple) or len(cache) != 4:
                raise ValueError(
                    "horizon-event cache must be (A, B, position, previous_sign)"
                )
            base_cache = cache[:3]
            previous_sign = cache[3]
        current_sign = g21.hard_sign(current)
        event = self._events_from_signs(current_sign, previous_sign)
        self._active_event_mask = event
        try:
            updated, next_base, diagnostics = g21.GLIMBitMeasureLayer.step(
                self,
                current,
                cache=base_cache,
                return_diagnostics=return_diagnostics,
            )
        finally:
            self._active_event_mask = None
        if diagnostics is not None:
            diagnostics["event_rate"] = event.detach().float().mean()
        return updated, (*next_base, current_sign.detach()), diagnostics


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
            f"GLIM3_25 checkpoint not found: {SOURCE_CHECKPOINT_PATH}"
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
    if result.get("code_version") != "GLIM3_25":
        raise AssertionError("26 must start from the exact GLIM3_25 checkpoint")
    if result.get("selected") != "direct_xnor":
        raise AssertionError("26 requires the selected direct-XNOR anchor")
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
    torch.manual_seed(SEED + 26001)
    model = g21.GLIMBitWordLM(data.frame_table.to(g21.DEVICE)).to(g21.DEVICE)
    probe = g21.DetachedSemanticProbe(
        g21.BINARY_DIM, len(data.char2idx)
    ).to(g21.DEVICE)
    model.load_state_dict(payload["model_state"], strict=True)
    probe.load_state_dict(payload["probe_state"], strict=True)
    if architecture == "direct_xnor":
        _replace_layers(model, g22.DirectXNORRelationLayer)
    elif architecture == "horizon_event_xnor":
        _replace_layers(model, HorizonEventXNORRelationLayer)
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
    rng = np.random.default_rng(SEED + 26002)
    count = TRAIN_STEPS * g21.BATCH_SIZE
    indices = rng.choice(
        len(data.train_starts), size=count, replace=False, shuffle=True
    )
    return data.train_starts[indices]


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
        SEED + 26003,
    )
    initial_prefix = g22.prefix_dependency(model, data)
    initial_order = g24.order_dependency(model, data)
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
                f"[26-TRAIN/{name}] {step}/{TRAIN_STEPS} "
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
        SEED + 26003,
    )
    final_prefix = g22.prefix_dependency(model, data)
    final_order = g24.order_dependency(model, data)
    runs, generation = g21.packed_generation_set21(model, data, f"26-{name}")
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
        f"[SOURCE-26] {SOURCE_CHECKPOINT_PATH} "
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

    candidate, model, probe, core_optimizer, probe_optimizer, scaler = _train_arm(
        "horizon_event_xnor",
        data,
        payload,
        sampled_starts,
        "horizon_event_xnor",
    )
    direct_bpc = direct["final_validation"]["glim_bpc"]
    candidate_bpc = candidate["final_validation"]["glim_bpc"]
    bpc_delta = candidate_bpc - direct_bpc
    direct_prefix = direct["final_prefix_dependency"]["prefix_dependency_bpc"]
    candidate_prefix = candidate["final_prefix_dependency"]["prefix_dependency_bpc"]
    prefix_delta = candidate_prefix - direct_prefix
    direct_order = direct["final_order_dependency"]["order_dependency_bpc"]
    candidate_order = candidate["final_order_dependency"]["order_dependency_bpc"]
    order_delta = candidate_order - direct_order
    generation = candidate["generation"]
    gates = {
        "bpc_cost": bpc_delta <= BPC_COST_GATE,
        "prefix_dependency_gain": prefix_delta >= PREFIX_GAIN_GATE,
        "repeat4": generation["repeat4"] <= REPEAT4_GATE,
        "cycle": generation["cycle"] <= CYCLE_GATE,
        "cross6": generation["cross6"] <= CROSS6_GATE,
        "unique": generation["unique"] >= UNIQUE_GATE,
        "parameter_neutral": candidate["parameters"] == direct["parameters"],
        "event_state_budget": EVENT_STATE_BITS <= 4096,
    }
    if all(gates.values()):
        verdict = "HORIZON_EVENT_RELATION_PASS"
        selected = "horizon_event_xnor"
        next_step = "GLIM3_27: run a 2k semantic-scaling checkpoint"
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
            "GLIM3_27: stop event gating and test relation-only horizon allocation"
        )
        long_horizon_recommendation = "DO_NOT_SCALE_YET"
        selected_checkpoint = direct_checkpoint

    relation_xnor_ops = g21.N_CONTEXT_LAYERS * g21.BINARY_DIM
    event_compare_ops = g21.N_CONTEXT_LAYERS * g21.BINARY_DIM
    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Can whole-horizon novelty arbitration preserve relation geometry "
            "while increasing useful prefix dependence?"
        ),
        "invariant": {
            "source": "GLIM3_25 selected direct-XNOR winner",
            "data": "same 50M corpus slice and vocabulary",
            "training_steps_per_arm": TRAIN_STEPS,
            "training_starts": "identical",
            "optimizer_state": "identical GLIM3_25 AdamW state",
            "packed_rotor": "k16/q8/p8",
        },
        "branch": {
            "formula": (
                "N_h=POPCOUNT(SIGN(H_t^h) XOR SIGN(H_t-1^h)); "
                "G_h=1[h=ARGMAX(N)]; R=SIGN(H) XNOR ROT(SIGN(M)); "
                "H'=Q6(H+2^-3*READ*G*R)"
            ),
            "new_parameters": 0,
            "event_state_bits_per_stream": EVENT_STATE_BITS,
            "event_compare_ops_per_token": event_compare_ops,
            "selected_horizons_per_layer": 1,
            "xnor_eligible_ops_per_token": relation_xnor_ops,
            "actual_packed_relation_xnor": 0,
        },
        "direct": direct,
        "candidate": candidate,
        "paired_deltas": {
            "bpc_candidate_minus_direct": float(bpc_delta),
            "prefix_dependency_candidate_minus_direct": float(prefix_delta),
            "order_dependency_candidate_minus_direct": float(order_delta),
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
    print("GLIM3 26 - HORIZON EVENT ARBITRATION VERDICT")
    print("=" * 118)
    print(
        f"BPC direct={direct_bpc:.4f} candidate={candidate_bpc:.4f} "
        f"delta={bpc_delta:+.4f}"
    )
    print(
        f"prefix-dependency direct={direct_prefix:+.4f} "
        f"candidate={candidate_prefix:+.4f} delta={prefix_delta:+.4f}"
    )
    print(
        f"order-dependency direct={direct_order:+.4f} "
        f"candidate={candidate_order:+.4f} delta={order_delta:+.4f}"
    )
    print(
        f"repeat4={generation['repeat4']:.4f} cycle={generation['cycle']:.4f} "
        f"cross6={generation['cross6']:.4f} unique={generation['unique']:.4f}"
    )
    print(
        f"event-state={EVENT_STATE_BITS} bits/stream "
        f"new-parameters={candidate['parameters'] - direct['parameters']}"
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
    print("[MODE] matched direct-XNOR vs whole-horizon event arbitration")
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    print(f"[PATH] checkpoint={SOURCE_CHECKPOINT_PATH}")
    data = g21.load_data()
    run(data)


if __name__ == "__main__":
    main()
