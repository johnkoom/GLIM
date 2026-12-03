#!/usr/bin/env python3
"""GLIM3_28: frozen per-horizon relation interference anatomy."""

import gc
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_21_COLAB as g21
import GLIM3_22_COLAB as g22
import GLIM3_24_COLAB as g24
import GLIM3_25_COLAB as g25
import GLIM3_26_COLAB as g26


CODE_VERSION = "GLIM3_28"
SOURCE_CHECKPOINT_PATH = os.environ.get(
    "GLIM3_28_SOURCE_CHECKPOINT",
    "/content/drive/MyDrive/glim3_27_relation_winner.pt",
)
RESULTS_PATH = os.environ.get(
    "GLIM3_28_RESULTS",
    "/content/drive/MyDrive/glim3_28_horizon_anatomy_results.json",
)

EVAL_WINDOWS = 256
BPC_COST_GATE = 0.015
PREFIX_RETENTION_GATE = -0.002
ORDER_GAIN_GATE = 0.002
SEED = g21.SEED

STATIC_ARMS = {
    "none": (),
    "h4": (4,),
    "h16": (16,),
    "h64": (64,),
    "h256": (256,),
    "short_4_16": (4, 16),
    "long_64_256": (64, 256),
}


class MaskedXNORRelationLayer(g22.DirectXNORRelationLayer):
    """Apply the direct relation only to a fixed set of time horizons."""

    def __init__(self, dim, active_horizons):
        super().__init__(dim)
        active_horizons = tuple(active_horizons)
        unknown = sorted(set(active_horizons) - set(g21.TIME_HORIZONS))
        if unknown:
            raise ValueError(f"unknown horizons: {unknown}")
        mask = torch.zeros(dim, dtype=torch.float32)
        for index, horizon in enumerate(g21.TIME_HORIZONS):
            if horizon in active_horizons:
                start = index * self.horizon_dim
                mask[start : start + self.horizon_dim] = 1.0
        self.register_buffer("relation_horizon_mask", mask, persistent=False)

    def _apply_context(self, current, memory):
        updated, read_gate = g21.GLIMBitMeasureLayer._apply_context(
            self, current, memory
        )
        relation = self._horizon_bind(current, memory)
        binary_read = (g21.hard_sign(read_gate - 0.5) + 1.0) * 0.5
        updated = g21.fixed_word(
            updated
            + g22.RELATION_SCALE
            * binary_read
            * self.relation_horizon_mask.to(current.dtype)
            * relation
        )
        return updated, read_gate


class HybridShortEventLongXNORLayer(g25.EventSelectiveXNORRelationLayer):
    """Keep long relations on and select the more novel short horizon."""

    @staticmethod
    def _events_from_signs(signs, previous):
        if previous is None:
            return torch.ones_like(signs)
        changed = (signs != previous).reshape(
            *signs.shape[:-1], len(g21.TIME_HORIZONS), -1
        )
        short_counts = changed[..., :2, :].sum(dim=-1)
        short_winner = short_counts.argmax(dim=-1)
        short_gates = F.one_hot(short_winner, num_classes=2).to(signs.dtype)
        long_gates = torch.ones(
            *short_gates.shape[:-1], 2, device=signs.device, dtype=signs.dtype
        )
        gates = torch.cat((short_gates, long_gates), dim=-1)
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
                    "hybrid cache must be (A, B, position, previous_sign)"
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


def _release(*objects):
    del objects
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_source_payload(data):
    if not os.path.exists(SOURCE_CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"GLIM3_27 checkpoint not found: {SOURCE_CHECKPOINT_PATH}"
        )
    payload = g21._torch_load_checkpoint(SOURCE_CHECKPOINT_PATH)
    required = {"model_state", "probe_state", "char2idx", "result", "architecture"}
    missing = sorted(required - set(payload))
    if missing:
        raise KeyError(f"source checkpoint missing keys: {missing}")
    result = payload["result"]
    if result.get("code_version") != "GLIM3_27":
        raise AssertionError("28 must start from the exact GLIM3_27 checkpoint")
    if result.get("selected") != "direct_xnor":
        raise AssertionError("28 requires the selected direct-XNOR anchor")
    if payload.get("architecture") != "direct_xnor":
        raise AssertionError("checkpoint architecture is not direct_xnor")
    if payload["char2idx"] != data.char2idx:
        raise AssertionError("checkpoint and corpus vocabularies differ")
    return payload


def _replace_layers(model, architecture):
    layers = []
    for base_layer in model.context_layers:
        if architecture == "all":
            layer = g22.DirectXNORRelationLayer(model.dim).to(g21.DEVICE)
        elif architecture == "event_all":
            layer = g26.HorizonEventXNORRelationLayer(model.dim).to(g21.DEVICE)
        elif architecture == "hybrid":
            layer = HybridShortEventLongXNORLayer(model.dim).to(g21.DEVICE)
        elif architecture in STATIC_ARMS:
            layer = MaskedXNORRelationLayer(
                model.dim, STATIC_ARMS[architecture]
            ).to(g21.DEVICE)
        else:
            raise ValueError(f"unknown architecture: {architecture}")
        layer.load_state_dict(base_layer.state_dict(), strict=True)
        layers.append(layer)
    model.context_layers = nn.ModuleList(layers)


def _build_arm(data, payload, architecture):
    torch.manual_seed(SEED + 28001)
    model = g21.GLIMBitWordLM(data.frame_table.to(g21.DEVICE)).to(g21.DEVICE)
    probe = g21.DetachedSemanticProbe(
        g21.BINARY_DIM, len(data.char2idx)
    ).to(g21.DEVICE)
    model.load_state_dict(payload["model_state"], strict=True)
    probe.load_state_dict(payload["probe_state"], strict=True)
    _replace_layers(model, architecture)
    model.eval()
    probe.eval()
    return model, probe


def _measure_arm(data, payload, architecture):
    model, probe = _build_arm(data, payload, architecture)
    with torch.inference_mode():
        validation = g21.evaluate(
            model,
            probe,
            data.val_starts,
            data.val_ids,
            EVAL_WINDOWS,
            SEED + 28002,
        )
        prefix = g22.prefix_dependency(model, data)
        order = g24.order_dependency(model, data)
    record = {
        "architecture": architecture,
        "validation": validation,
        "prefix_dependency": prefix,
        "order_dependency": order,
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }
    print(
        f"[28-ARM/{architecture}] BPC={validation['glim_bpc']:.4f} "
        f"prefix={prefix['prefix_dependency_bpc']:+.4f} "
        f"order={order['order_dependency_bpc']:+.4f}"
    )
    del model
    del probe
    _release()
    return record


def run(data):
    payload = _load_source_payload(data)
    print(
        f"[SOURCE-28] {SOURCE_CHECKPOINT_PATH} strict-load=PASS "
        "vocab=PASS architecture=direct_xnor"
    )
    architectures = [
        "all",
        "none",
        "h4",
        "h16",
        "h64",
        "h256",
        "short_4_16",
        "long_64_256",
        "event_all",
        "hybrid",
    ]
    arms = {
        architecture: _measure_arm(data, payload, architecture)
        for architecture in architectures
    }
    baseline = arms["all"]
    baseline_bpc = baseline["validation"]["glim_bpc"]
    baseline_prefix = baseline["prefix_dependency"]["prefix_dependency_bpc"]
    baseline_order = baseline["order_dependency"]["order_dependency_bpc"]
    comparisons = {}
    admissible = []
    for architecture in architectures[1:]:
        arm = arms[architecture]
        bpc_delta = arm["validation"]["glim_bpc"] - baseline_bpc
        prefix_delta = (
            arm["prefix_dependency"]["prefix_dependency_bpc"] - baseline_prefix
        )
        order_delta = (
            arm["order_dependency"]["order_dependency_bpc"] - baseline_order
        )
        gates = {
            "bpc_cost": bpc_delta <= BPC_COST_GATE,
            "prefix_retained": prefix_delta >= PREFIX_RETENTION_GATE,
            "order_gain": order_delta >= ORDER_GAIN_GATE,
        }
        score = prefix_delta + order_delta - max(0.0, bpc_delta)
        comparisons[architecture] = {
            "bpc_delta": float(bpc_delta),
            "prefix_delta": float(prefix_delta),
            "order_delta": float(order_delta),
            "score": float(score),
            "gates": gates,
        }
        if all(gates.values()):
            admissible.append((score, architecture))

    if admissible:
        admissible.sort(reverse=True)
        selected = admissible[0][1]
        verdict = "FROZEN_HORIZON_COMPOSITION_CANDIDATE"
        next_step = f"GLIM3_29: matched 250-step training for {selected}"
    else:
        selected = "all"
        verdict = "NO_FROZEN_COMPOSITION_PASS"
        next_step = (
            "GLIM3_29: use the anatomy map to construct one complementary hybrid"
        )

    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Which binary relation horizons support content retention versus "
            "order sensitivity, and does the short-event/long-static hybrid "
            "combine both without training?"
        ),
        "invariant": {
            "source": "GLIM3_27 selected direct-XNOR winner",
            "training_steps": 0,
            "backward": 0,
            "optimizer": 0,
            "parameter_change": 0,
            "validation_windows_per_arm": EVAL_WINDOWS,
        },
        "arms": arms,
        "comparisons_to_all": comparisons,
        "verdict": verdict,
        "selected": selected,
        "next": next_step,
        "claims": {
            "packed_output_binary_executed": True,
            "packed_core_executed": 0,
            "packed_relation_xnor_executed": 0,
            "speed_superiority_claimed": False,
        },
    }
    _atomic_json_dump(result, RESULTS_PATH)
    print("\n" + "=" * 118)
    print("GLIM3 28 - FROZEN PER-HORIZON INTERFERENCE ANATOMY VERDICT")
    print("=" * 118)
    for architecture in architectures[1:]:
        comparison = comparisons[architecture]
        print(
            f"[{architecture}] dBPC={comparison['bpc_delta']:+.4f} "
            f"dPrefix={comparison['prefix_delta']:+.4f} "
            f"dOrder={comparison['order_delta']:+.4f} "
            f"pass={all(comparison['gates'].values())}"
        )
    print(f"training=0 backward=0 optimizer=0 parameter-change=0")
    print(f"[VERDICT] {verdict} selected={selected}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    return result


def main():
    print(f"[DEVICE] {g21.DEVICE} | AMP={g21.USE_AMP} dtype={g21.AMP_DTYPE}")
    print("[MODE] frozen per-horizon relation anatomy; no training/backward/optimizer")
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    print(f"[PATH] checkpoint={SOURCE_CHECKPOINT_PATH}")
    data = g21.load_data()
    run(data)


if __name__ == "__main__":
    main()
